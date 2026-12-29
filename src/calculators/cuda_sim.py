"""Bounded CUDA teaching interpreter. No compiler, Python evaluation or supplied host calls.

Threads are coroutines. A block advances only when every live lane reaches
the same barrier. Global/shared access records are compared by barrier
epoch, never by the arbitrary iteration order of this interpreter.
"""
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass,field

class Unsupported(ValueError):
    pass

def require(condition, why):
    if not condition:
        raise Unsupported(why)

def dim3(v):
    v=(v,) if isinstance(v,int) else tuple(v)
    require(1<=len(v)<=3 and all(type(t)==int and 0<t<=2**31-1 for t in v),'无效启动维度')
    return v+(1,)*(3-len(v))

def coords(i,dims):
    x,y,z=dim3(dims)
    require(0<=i<x*y*z,'编号越界')
    return i%x,i//x%y,i//(x*y)

def linear(pos,dims):
    x,y,z=dim3(dims)
    a,b,c=tuple(pos)+(0,)*(3-len(pos))
    require(0<=a<x and 0<=b<y and 0<=c<z,'线程坐标越界')
    return (c*y+b)*x+a

def warp_groups(n,width=32):
    require(0<n<=65536 and 0<width<=128,'束规模超限')
    for i in range(0,n,width):
        yield range(i,min(i+width,n))

def split_warps(threads,predicate,width=32):
    masks=[]
    for lanes in warp_groups(threads,width):
        yes=sum(1<<(i%width) for i in lanes if predicate(i))
        masks.append((yes,(1<<len(lanes))-1-yes))
    return masks

def bank_reads(words,banks):
    require(0<banks<=1024 and words,'缺少 bank 数或字地址')
    counts=Counter(w%banks for w in set(words))
    return dict(unique=len(set(words)),touched=len(counts),depth=max(counts.values()))

def segments(starts,size,sector):
    require(0<size<=64 and 0<sector<=65536 and starts and min(starts)>=0,'访存参数无效')
    touched={i for a in starts for i in range(a//sector,(a+size-1)//sector+1)}
    return dict(sectors=len(touched),payload=size*len(starts),actual=sector*len(touched),
                span=max(starts)-min(starts)+size,first=min(touched),last=max(touched))

TOKEN=re.compile(r'0[xX][0-9a-fA-F]+|\d+(?:\.\d+)?[fF]?|[A-Za-z_]\w*(?:\.[xyz]\b)?|'
                 r'<<=|>>=|>>|<<|==|!=|<=|>=|\+\+|--|&&|\|\||[+\-*/%&|^]=|[][{}();,?:~!+\-*/%&|^<>=]')
NAME=re.compile(r'[a-zA-Z_]\w*$')
PREC={op:n for n,level in enumerate(('||','&&','|','^','&','== !=','< <= > >=','<< >>','+ -','* / %'),1)for op in level.split()}
SIZES={'int':4,'unsigned':4,'float':4,'double':8,'half':2,'char':1,'short':2,'long':4,'bool':1,'size_t':8,'int32_t':4,'uint32_t':4}

def tokens(s):
    require(len(s)<=16000,'代码过长')
    s=re.sub(r'//[^\n]*|/\*.*?\*/',' ',s,flags=re.S)
    pos=0;ts=[]
    for m in TOKEN.finditer(s):
        require(not s[pos:m.start()].strip(),'含有不支持的 CUDA 语法')
        ts.append(m[0]);pos=m.end()
    require(not s[pos:].strip()and len(ts)<=3000,'语法或规模超限')
    return ts

class Parser:
    def __init__(self,s):
        self.ts=tokens(s);self.i=0
    def peek(self):return self.ts[self.i] if self.i<len(self.ts) else ''
    def take(self,key=None):
        x=self.peek()
        require(x and (key is None or x==key),'无法解析，预期 '+str(key))
        self.i+=1
        return x
    def eat(self,x):
        if self.peek()==x:self.i+=1;return True
        return False
    def expr(self,minp=0):
        a=self.take()
        if a in ('!','~','-','+'):v=('unary',a,self.expr(11))
        elif a=='(':
            v=self.expr();self.take(')')
        elif a[0].isdigit():
            require(len(a)<32,'数值常量过长')
            v=('num',int(a,16)if a.lower().startswith('0x')else float(a.rstrip('fF')) if '.' in a or a.endswith(('f','F'))else int(a))
        else:
            require(a[0].isalpha()or a[0]=='_','无效标识符')
            if self.eat('('):
                require(a in ('min','max','abs'),'函数不在支持范围')
                args=[self.expr()]
                while self.eat(','):args.append(self.expr())
                self.take(')')
                require(len(args)==(1 if a=='abs'else 2),'函数参数错误')
                v=('call',a,args)
            else:v=self.reference(a)
        while self.peek() in PREC and PREC[self.peek()]>=minp:
            op=self.take();v=('bin',op,v,self.expr(PREC[op]+1))
        if minp==0 and self.eat('?'):
            left=self.expr();self.take(':');v=('if',v,left,self.expr())
        return v
    def reference(self,a):
        indices=[]
        while self.eat('['):
            indices.append(self.expr());self.take(']')
        return ('ref',a,indices)
    def action(self):
        if self.peek()in ('++','--'):
            op=self.take();return ('set',self.reference(self.take()),op[0]+'=',('num',1))
        ref=self.reference(self.take());op=self.take()
        if op in ('++','--'):return ('set',ref,op[0]+'=',('num',1))
        require(op in ('=','+=','-=','*=','/=','%=','>>=','<<=','&=','|=','^='),'仅支持赋值及递增')
        return ('set',ref,op,self.expr())
    def simple(self):
        shared=self.eat('__shared__')
        self.eat('const')
        if self.peek()in SIZES:
            typ=self.take()
            if typ=='unsigned':self.eat('int')
            statements=[]
            while True:
                ref=self.reference(self.take())
                require(NAME.fullmatch(ref[1]),'声明不合法')
                if ref[2]:
                    require(shared,'不支持局部数组')
                    statements.append(('alloc',ref,SIZES[typ]))
                else:
                    require(not shared,'只支持共享数组')
                    statements.append(('decl',ref[1],self.expr() if self.eat('=')else None))
                if not self.eat(','):break
            return ('seq',statements)
        return self.action()
    def statement(self):
        if self.eat('{'):
            body=[]
            while not self.eat('}'):body.append(self.statement())
            return ('seq',body)
        if self.eat(';'):return ('seq',[])
        if self.eat('if'):
            self.take('(');cond=self.expr();self.take(')');a=self.statement()
            return ('cond',cond,a,self.statement() if self.eat('else')else ('seq',[]))
        if self.eat('for'):
            self.take('(');first=self.simple();self.take(';')
            test=self.expr();self.take(';');step=self.action();self.take(')')
            return ('for',first,test,step,self.statement())
        if self.eat('__syncthreads'):
            self.take('(');self.take(')');node=('barrier',self.i)
        elif self.eat('return'):node=('return',)
        elif self.eat('atomicAdd'):
            self.take('(');self.take('&');ref=self.reference(self.take());self.take(',')
            node=('atomic',ref,self.expr());self.take(')')
        else:node=self.simple()
        self.take(';')
        return node

def expression(s):
    p=Parser(s);node=p.expr();require(not p.peek(),'表达式未完整匹配')
    return node

def checked(x):
    require(type(x) in (float,int,bool)and abs(x)<=2**63-1,'超出教学数值范围')
    return int(x) if type(x)==bool else x

def binary(op,a,b):
    if op in ('<<','>>'):require(type(b)==int and 0<=b<63,'移位量非法')
    if op in ('/','%'):
        require(b!=0,'除以零')
        if isinstance(a,int) and isinstance(b,int):
            q=abs(a)//abs(b)*(-1 if (a<0)!=(b<0) else 1)
            return q if op=='/' else a-b*q
    ops={'+':lambda:a+b,'-':lambda:a-b,'*':lambda:a*b,'/':lambda:a/b,
         '<<':lambda:a<<b,'>>':lambda:a>>b,'&':lambda:a&b,'|':lambda:a|b,'^':lambda:a^b,
         '==':lambda:a==b,'!=':lambda:a!=b,'<':lambda:a<b,'>':lambda:a>b,'<=':lambda:a<=b,'>=':lambda:a>=b,
         '&&':lambda:bool(a and b),'||':lambda:bool(a or b)}
    require(op in ops,'不支持的运算')
    return checked(ops[op]())

def evaluate(node,env,read=None):
    def ev(x):return evaluate(x,env,read)
    kind=node[0]
    if kind=='num':return checked(node[1])
    if kind=='ref':
        _,a,indices=node
        if indices:
            require(read is not None,'缺少数组')
            return read(a,tuple(ev(i)for i in indices))
        require(a in env and env[a]is not None,'未定义或未初始化的变量 '+a)
        return checked(env[a])
    if kind=='unary':
        x=ev(node[2]);op=node[1]
        return checked(-x if op=='-'else x if op=='+'else ~x if op=='~'else not x)
    if kind=='call':return checked({'min':min,'max':max,'abs':abs}[node[1]](*(ev(v)for v in node[2])))
    if kind=='if':return ev(node[2]if ev(node[1])else node[3])
    _,op,left,right=node
    a=ev(left)
    if op=='&&'and not a:return 0
    if op=='||'and a:return 1
    return binary(op,a,ev(right))

@dataclass
class Trace:
    arrays:dict
    issues:list=field(default_factory=list)
    counters:Counter=field(default_factory=Counter)
    shared_bytes:int=0
    def report(self,code,message):
        self.counters[code]+=1
        if len(self.issues)<12 and sum(x['type']==code for x in self.issues)<3:
            self.issues.append({'type':code,'message':message})
    def summary(self):
        lines=[f"模拟 {self.counters['threads']} 个线程，块内静态共享区 {self.shared_bytes} B，完成 {self.counters['barriers']} 次块级屏障。"]
        lines.extend(x['message']for x in self.issues)
        if not self.issues:lines.append('给定输入上未发现越界、未初始化读、屏障分歧或访存竞争。')
        else:lines.append('存在诊断，不能把此执行顺序下的输出当作唯一结果。')
        return '\n'.join(lines)

def simulate(code,*,block,grid=1,arrays=None,params=None,max_ops=400000,cancel=None):
    """Interpret a kernel body on copied one-dimensional global buffers. None means uninitialized."""
    bd,gd=dim3(block),dim3(grid)
    require(math.prod(bd)<=1024 and math.prod(bd)*math.prod(gd)<=16384,'模拟最多 16384 个线程，每块最多 1024')
    arrays=arrays or {};params=params or {}
    require(sum(len(a)for a in arrays.values())<=131072,'全局缓冲区太大')
    data={k:list(a)for k,a in arrays.items()}
    trace=Trace(data)
    p=Parser(code.strip())
    body=[]
    while p.peek():body.append(p.statement())
    require(body,'未提供核函数体')
    root=('seq',body)
    budget=min(max_ops,1000000)
    global_log={}
    def tick():
        nonlocal budget
        budget-=1
        require(budget>=0,'超出步数限制')
        if cancel and budget%2048==0:cancel()
    class Exit(Exception):pass
    def lane(tid):
        env=dict(params)
        for var,vec in [('threadIdx',coords(tid,bd)),('blockIdx',coords(bid,gd)),('blockDim',bd),('gridDim',gd)]:
            env.update({var+'.'+axis:value for axis,value in zip('xyz',vec)})
        label=f'块 {bid}、线程 {tid}'
        def memory(name,indices,value=None,mode='read'):
            tick()
            local=name in shared
            buf=shared[name] if local else data.get(name)
            require(buf is not None,'缺少数组 '+name)
            shape=dims[name] if local else (len(buf),)
            require(len(shape)==len(indices)and all(type(i)==int for i in indices),'下标维度或类型不符')
            idx=0
            for x,n in zip(indices,shape):
                if not 0<=x<n:
                    trace.report('bounds',f'{label} 对 {name}{indices} 访问越界，形状为 {shape}。')
                    return 0
                idx=idx*n+x
            key=(name,idx);writing=mode!='read';atomic=mode=='atomic'
            # One read witness and a second distinct reader suffice to detect write/read hazards.
            def observe(log,actor):
                last=log.setdefault(key,{})
                old=last.get('write')
                if old and old[0]!=actor and not (atomic and old[1]):
                    trace.report('race',f'{label} 与 {old[2]} 对 {name}[{idx}] 有未同步的访问。')
                if writing:
                    for who,loc in last.get('read',{}).items():
                        if who!=actor:
                            trace.report('race',f'{label} 写 {name}[{idx}] 与 {loc} 的读之间缺少同步。')
                            break
                    last['write']=(actor,atomic,label)
                elif len(last.setdefault('read',{}))<2:last['read'][actor]=label
            observe(epoch_log,tid)
            if not local:observe(global_log,bid)
            trace.counters[mode]+=1
            if not writing or atomic:
                old=buf[idx]
                if old is None:
                    trace.report('uninitialized',f'{label} 读取未初始化的 {name}[{idx}]。')
                    old=0
                if not writing:return old
                value=checked(old+value)
            buf[idx]=checked(value)
        def ev(expr):tick();return evaluate(expr,env,memory)
        def execute(node):
            tick()
            kind=node[0]
            if kind=='seq':
                for sub in node[1]:yield from execute(sub)
            elif kind=='decl':
                require(node[1]not in data and node[1]not in shared,'同名变量遮蔽')
                env[node[1]]=ev(node[2])if node[2]else None
            elif kind=='alloc':
                _,name,indices=node[1];shape=tuple(ev(i)for i in indices)
                require(all(type(x)==int and x>0 for x in shape)and math.prod(shape)<=32768,'共享数组形状不合法')
                require(name not in data and dims.get(name,shape)==shape,'共享数组大小不一致')
                if name not in shared:
                    require(sum(map(len,shared.values()))+math.prod(shape)<=65536,'共享区过大')
                    dims[name]=shape;shared[name]=[None]*math.prod(shape);sizes[name]=math.prod(shape)*node[2]
            elif kind=='cond':
                yield from execute(node[2]if ev(node[1])else node[3])
            elif kind=='for':
                yield from execute(node[1])
                while ev(node[2]):
                    yield from execute(node[4]);yield from execute(node[3])
            elif kind=='return':raise Exit
            elif kind=='barrier':yield node[1]
            else:
                _,name,indices=node[1];loc=tuple(ev(i) for i in indices)
                if kind=='atomic':
                    require(loc,'原子操作需要数组地址')
                    memory(name,loc,ev(node[2]),'atomic');return
                value=ev(node[3]);op=node[2]
                if op!='=':value=binary(op[:-1],ev(node[1]),value)
                if loc:memory(name,loc,value,'write')
                else:
                    require(name in env and '.'not in name,'非法赋值 '+name)
                    env[name]=value
        try:yield from execute(root)
        except Exit:return
    for bid in range(math.prod(gd)):
        shared={};sizes={};dims={};epoch_log={}
        lanes=[lane(i)for i in range(math.prod(bd))]
        trace.counters['threads']+=len(lanes)
        while True:
            points=Counter(next(t,None)for t in lanes)
            trace.shared_bytes=max(trace.shared_bytes,sum(sizes.values()))
            if len(points)>1:
                trace.report('barrier',f'块 {bid} 中仅部分线程到达同一屏障或到达了不同屏障，无法按全块同步继续。')
                break
            if None in points:break
            trace.counters['barriers']+=1;epoch_log.clear()
    return trace
