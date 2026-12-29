"""Small numeric tool language. No source text, answer options, labels, or file access."""
from fractions import Fraction as F
from math import ceil,floor,gcd,prod
import ast,operator,re

import cuda_sim
from gpu_costs import resource_table
from measurement import Result

# A tool's contract describes its parameters, never a pattern to match a user's question.
CATALOG={
    'count':'范围长度 n, 单个下标 i 的条件。枚举 i=0..n-1 的命中数',
    'divergent':'线程总数, 束宽, 线程 i 的布尔表达式，模拟统计混合束',
    'sumover':'项数 n, 用变量 i 表达的通项，对 i=0..n-1 求和',
    'span':'元素数量，首地址步长字节和每个元素的字节数',
    'degrees':'节点分组计数、各组的出度',
    'leading':'行坐标、列坐标、主维间距、元素字节数、列主序标志',
    'share':'任务规模、设备编号、设备与速度两个对应的列表',
    'layout':'各轴尺寸、坐标、元素字节数和列主序标志，按数组声明顺序',
    'pool':'束宽、各组活跃人数和是否包含每个满束的互补路径',
    'grid':'启动配置给定的块数列表和每块各维长度',
    'bounds':'序列长度、单边半径、中心间隔，求不填充的完整窗口区间',
    'steps':'起始线程数量、排他边界、网格步长、轮次，求各轮参与规模',
    'matmul':'M、N、K，求乘加数和每个输入的复用次数',
    'bitpath':'输入掩码、逐层谓词列表、各层取真或取假标志列表、位宽',
    'calc':'任意算式，可嵌套运算，例如 calc(ceil(59/8)*8-59)',
    'percent':'比例算式，传分数而非百分数',
    'bytes':'一个求字节数的算式，或每个元素字节数和各维尺寸，各参数相乘',
    'array':'数组元素字节数, 份数, 每个数组的元素总数...，计算总内存',
    'occupancy':'每块线程数, SM最大warp数, SM最大块数, 每线程寄存器, SM寄存器, 每块共享量, SM共享量, warp宽。共享量单位需一致，未给出的限制填0',
    'launch':'逻辑尺寸列表, 块尺寸列表, 每线程连续元素数。列出网格、末块有效数、越界数',
    'coordinate':'块尺寸列表, 块内坐标列表, warp宽。求线性编号和束内位置',
    'warp':'块数, 每块线程数, 束宽，求线程束数量和闲置槽',
    'simd':'束宽, 每段活跃人数列表, 每段指令条数列表，含公共段',
    'bank':'线程数, bank数, 跨度(字)，求不同字的冲突度',
    'traffic':'元素字节数, 段字节数, 首个元素下标, 元素步长, 线程数，假设基址对齐',
    'gather':'元素字节数, 段字节数, 访问的元素下标列表，基址对齐',
    'window':'输出各轴长度列表, 核各轴长度列表, 步长，求连续输入和halo',
    'conv':'输入各轴长度列表, 核各轴长度列表, 步长, 每侧填充, 膨胀率，求输出形状',
    'dot':'两个等长列表，求点积',
    'filter1d':'输入列表, 权重列表, 步长, 是否翻转(1或0)，无填充',
    'series':'多个独立算式，用逗号隔开，按顺序返回全部值',
    'mask':'位运算表达式, 位宽，可用十六进制和二进制',
}
def check(ok,reason='参数数量、范围或单位不合要求'):
    if not ok:raise ValueError(reason)

def bounded(n):
    check(type(n)in(int,F)and abs(n)<=10**24 and F(n).denominator<=10**18,'数值超限')
    return n

def integer(n):
    check(type(n)in(int,F)and int(n)==n,'此参数必须为整数')
    return int(n)

def values(a):
    check(isinstance(a,list)and 0<len(a)<=128,'需要长度在 1 到 128 的列表')
    return [integer(x)for x in a]

# Names and arity constrain the generated call, never the question.
SLOTS = {
    'occupancy': 'threads_per_block,max_warps,max_blocks,regs_per_thread,total_regs,shared_per_block_KiB,total_shared_KiB,warp_width',
    'warp':'blocks,threads_per_block,warp_width',
    'bank':'lanes,banks,stride_words',
    'traffic':'item_bytes,sector_bytes,first_index,stride_elements,lanes'
}

def params(code):
    """Parse numeric literals and evaluate only explicitly allowed nodes."""
    check(len(code)<520 and re.fullmatch(r'[\w .,()\[\]+*/%<>!=&|^~\-]+',code,re.ASCII),'不支持的表达式字符')
    tree=ast.parse(code,mode='eval')
    nodes=list(ast.walk(tree))
    check(len(nodes)<=196 and isinstance(tree.body,ast.Call) and isinstance(tree.body.func,ast.Name) ,'必须是单个工具调用')
    index=None
    budget=100000
    def val(n):
        nonlocal budget
        budget-=1
        check(budget>=0,'表达式运行次数超限')
        if isinstance(n,ast.Name)and n.id=='i'and index is not None:return index
        if isinstance(n,ast.Compare)and len(n.ops)==1:
            fn={ast.Gt:operator.gt,ast.GtE:operator.ge,ast.Lt:operator.lt,ast.LtE:operator.le,ast.Eq:operator.eq,ast.NotEq:operator.ne}.get(type(n.ops[0]))
            check(fn)
            return int(fn(bounded(val(n.left)),bounded(val(n.comparators[0]))))
        if type(n)is ast.Constant and type(n.value)in(int,float):
            src=ast.get_source_segment(code,n)
            check(len(src)<=28 and (type(n.value)is int or 'e' not in src.lower()),'数值常量过长')
            return bounded(n.value if type(n.value)is int else F(src))
        if type(n) is ast.UnaryOp and type(n.op) in (ast.USub,ast.UAdd,ast.Invert):
            v=bounded(val(n.operand))
            return bounded(-v if type(n.op)is ast.USub else ~integer(v)if type(n.op)is ast.Invert else v)
        if type(n)is ast.List:return [bounded(val(i))for i in n.elts]
        if type(n)is ast.BinOp:
            a,b=bounded(val(n.left)),bounded(val(n.right))
            if isinstance(n.op,ast.Pow):
                check(0<=integer(b)<=20,'指数超限')
                return bounded(a**int(b))
            if isinstance(n.op,(ast.LShift,ast.RShift,ast.BitAnd,ast.BitOr,ast.BitXor)):
                a,b=integer(a),integer(b)
                if isinstance(n.op,(ast.LShift,ast.RShift)):check(0<=b<=63,'移位数超限')
            op={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:lambda x,y:F(x)/F(y),
                ast.FloorDiv:operator.floordiv,ast.Mod:operator.mod,ast.LShift:operator.lshift,ast.RShift:operator.rshift,
                ast.BitAnd:operator.and_,ast.BitOr:operator.or_,ast.BitXor:operator.xor}.get(type(n.op))
            check(op,'不支持的运算')
            return bounded(op(a,b))
        if type(n)is ast.Call and type(n.func)is ast.Name and not n.keywords and 0<len(n.args)<=32:
            a=[bounded(val(i))for i in n.args];name=n.func.id
            if name in ('max','min','sum','prod'):return bounded({'max':max,'min':min,'sum':sum,'prod':prod}[name](a))
            if name in ('abs','floor','ceil')and len(a)==1:return bounded({'abs':abs,'floor':floor,'ceil':ceil}[name](a[0]))
            if name=='gcd':return bounded(gcd(*map(integer,a)))
            if name=='ceildiv'and len(a)==2:return bounded(ceil(F(a[0])/F(a[1])))
        raise ValueError('只接受常量、列表和白名单数值运算')
    name=tree.body.func.id
    check(name in CATALOG,'未注册的工具')
    if tree.body.keywords:
        check(not tree.body.args and name in SLOTS,'工具不接受这些命名参数')
        check([kw.arg for kw in tree.body.keywords]==SLOTS[name].split(','),'命名参数缺失或重复')
        return name,[val(kw.value) for kw in tree.body.keywords]
    if name in ('divergent','count','sumover'):
        seq=tree.body.args
        check(len(seq)==(3 if name=='divergent'else 2))
        n=integer(val(seq[0]));check(0<n<=8192,'枚举范围应在 1 至 8192 内')
        check(any(isinstance(t,ast.Name) and t.id=='i' for t in ast.walk(seq[-1])),'通项缺少 i')
        w=integer(val(seq[1]))if name=='divergent'else 1
        arr=[]
        for index in range(n):
            arr.append(bounded(val(seq[-1])))
        return name,[arr,w]
    return name,[val(a)for a in tree.body.args]

def run(code):
    name,args=params(code)
    def end(x,unit='',why='',metrics=()):
        if isinstance(x,tuple):
            for v in x:bounded(v)
        elif not isinstance(x,str):bounded(x)
        r=Result(name,x,unit,why)
        return Result(name,x,unit,(why+' 'if why else '')+f'{code} = {r.display()}。',metrics)
    if name in ('divergent','count','sumover'):
        arr,w=args
        if name=='divergent':
            groups=cuda_sim.split_warps(len(arr),lambda i:bool(arr[i]),w)
            return end(sum(bool(t and f)for t,f in groups),'warp',f'按束宽 {w} 分组，逐线程求谓词，两侧都非空才算发散。')
        return end(sum(bool(x)for x in arr)if name=='count'else sum(arr),'',f'枚举 i 从 0 到 {len(arr)-1}。')
    if name=='bytes' and len(args)>1:
        check(len(args)<=10 and all(integer(x)>0 for x in args))
        args=[bounded(prod(args))]
    if name in ('calc','percent','bytes'):
        check(len(args)==1)
        x=bounded(args[0])
        if name=='bytes':check(integer(x)>=0)
        if name=='calc':
            check(any(isinstance(a,(ast.Call,ast.BinOp)) for a in ast.walk(ast.parse(code,mode='eval').body.args[0])), '应生成算式，单个常量不足以核算')
        return end(x,{'calc':'','percent':'ratio','bytes':'bytes'}[name])
    if name=='series':
        check(1<len(args)<=20)
        return end(tuple(bounded(v)for v in args),'vector')
    if name=='mask':
        v,w=map(integer,args);check(1<=w<=64)
        return end(format(v&((1<<w)-1),f'0{w}b'),'mask','仅保留低位。')
    if name=='span':
        n,delta,size=map(integer,args)
        check(n>0 and size>0)
        distance=abs(delta)*(n-1)
        return end(distance+size,'bytes',f'{n} 个元素共 {n-1} 个起址间隔，首址相距 {distance} B，加末项长度 {size} B。',(('起址间距',distance,'bytes'),))
    if name=='degrees':
        counts,degrees=map(values,args)
        check(len(counts)==len(degrees)and min(counts+degrees)>=0)
        total=sum(a*b for a,b in zip(counts,degrees))
        return end(total,'',f'有向边数等于所有节点出度之和，各类贡献为 {[a*b for a,b in zip(counts,degrees)]}。')
    if name=='share':
        amount,target=map(integer,args[:2]);ids,rates=map(values,args[2:])
        check(target in ids and len(set(ids))==len(ids)==len(rates) and len(rates)>=2 and min(rates)>0 and amount>0)
        rate=rates[ids.index(target)]
        return end(F(amount*rate,sum(rates)),'',f'等时按速率分配。设备 {target} 的份额为 {rate}/{sum(rates)}，乘以任务量 {amount}。')
    if name=='leading':
        i,j,ld,size,col=map(integer,args)
        check(min(i,j)>=0 and 0<size<=64 and col in (0,1))
        major,minor=(j,i)if col else(i,j)
        check(minor<ld)
        pos=major*ld+minor
        return end(pos*size,'bytes',f'元素偏移 {major}×{ld}+{minor}={pos}，再乘 {size} B。',(('元素偏移',pos,''),))
    if name=='layout':
        dims,pos=map(values,args[:2]);size,cols=map(integer,args[2:])
        check(cols in (0,1)and 0<size<=64 and len(dims)==len(pos)and all(0<=v<n for n,v in zip(dims,pos)))
        x=0
        for n,v in list(zip(dims,pos))[::(-1 if cols else 1)]:x=x*n+v
        return end(x*size,'bytes',f'线性下标 {x}，每项 {size} 字节。',(('线性下标',x,''),))
    if name=='grid':
        grid,block=map(values,args)
        check(1<=len(grid)<=3 and 1<=len(block)<=3 and min(grid+block)>0 and prod(block)<=1024)
        return end(prod(grid)*prod(block),'thread',f'网格有 {prod(grid)} 块，每块 {prod(block)} 线程，按启动配置相乘。')
    if name=='pool':
        w=integer(args[0]);active=values(args[1])
        both=integer(args[2]) if len(args)==3 else 0
        check(len(args) in (2,3)and w>0 and both in (0,1)and all(0<=v<=w for v in active))
        n=sum(active)
        blocks=(n+w-1)//w
        proof=f'同一 PC 下的 {n} 个活跃线程按每束 {w} 人重组，得到 {blocks} 束。'
        if both:
            complement=w*len(active)-n
            other=(complement+w-1)//w
            proof+=f'若原束全满，另一条路径有 {complement} 人，单独重组为 {other} 束。两条路径数相加。'
            blocks+=other
        return end(blocks,'warp',proof)
    if name=='bounds':
        n,r,step=map(integer,args)
        check(n>2*r>=0 and step>0)
        last=r+((n-1-2*r)//step)*step
        return end((r,last),'interval',f'左右各需 {r} 项，最后可用下标是 {n-1}。',(('输出个数',(last-r)//step+1,''),))
    if name=='steps':
        threads,n,step,turn=map(integer,args)
        check(0<threads<=65536 and min(n,step,turn)>0)
        visits=[max(0,(n-i+step-1)//step) for i in range(threads)]
        total=sum(t>=turn for t in visits);exact=sum(t==turn for t in visits)
        return Result(name,f'至少 {total}，恰好 {exact}','text',f'{code}。第 {turn} 轮仍活跃的有 {total} 个线程，恰好执行这么多轮的有 {exact} 个线程。',(('至少',total,''),('恰好',exact,'')))
    if name=='matmul':
        m,n,k=map(integer,args);check(min(m,n,k)>0)
        return end(m*n*k,'times',f'M×K 与 K×N 相乘，{m*n} 个输出各做 {k} 次乘加。每个左矩阵元素理论复用 {n} 次，右矩阵元素 {m} 次。',(('左元素复用',n,''),('右元素复用',m,'')))
    if name=='bitpath':
        start=integer(args[0]);masks,truth=map(values,args[1:3]);w=integer(args[3])
        check(len(args)==4 and 0<w<=64 and len(masks)==len(truth) and set(truth)<={0,1})
        check(all(0<=v<1<<w for v in masks+[start]),'掩码超出给定位宽')
        v=start;trace=[]
        for m,t in zip(masks,truth):
            v&=m if t else ~m
            trace.append(format(v,f'0{w}b'))
        return end(trace[-1],'mask','从入口集合按层与谓词或其补集相交，逐层得到 '+' → '.join(trace)+'。')
    if name=='dot':
        x,y=map(values,args);check(len(x)==len(y))
        return end(sum(i*j for i,j in zip(x,y)),'','对齐元素相乘后求和。')
    if name=='filter1d':
        x,y=map(values,args[:2]);step,flip=map(integer,args[2:])
        check(0<step<=2**25 and flip in (0,1)and len(x)>=len(y))
        if flip:y.reverse()
        a=tuple(sum(v*t for v,t in zip(x[i:],y)) for i in range(0,len(x)-len(y)+1,step))
        return end(a,'vector','滑窗内逐项点乘并求和。')
    if name in ('window','conv','launch','coordinate'):
        a,b=map(values,args[:2])
        check(len(a)==len(b)<=3 and all(0<x<=10**7 for x in a))
        c,*others=map(integer,args[2:])
        check(0<c<=10**7 and len(others)==(2 if name=='conv'else 0))
        if name=='coordinate':
            i=cuda_sim.linear(b,a);check(prod(a)<=1024 and c<=128)
            return end(divmod(i,c),'pair',f'按 x 最快展开后线性编号为 {i}，对束宽 {c} 求商与余数。')
        check(all(0<x<=10**7 for x in b))
        if name=='window':
            shape=[(o-1)*c+k for o,k in zip(a,b)]
            overlap=max(0,shape[0]-a[0]*c)*prod(shape[1:])
            return end(prod(shape),'element',f'连续输入矩形 {shape}，比输出多 {prod(shape)-prod(a)} 项。沿第一个轴相邻的输出块需要的输入区重叠 {overlap} 项。',(('输入区重叠',overlap,''),))
        if name=='conv':
            pad,dil=others;check(0<=pad<=10**7 and 0<dil<=10**7)
            shape=[(o+2*pad-1-dil*(k-1))//c+1 for o,k in zip(a,b)]
            check(min(shape)>0,'有效窗口为空')
            return end(prod(shape),'element',f'每轴向下取整后加一，输出形状 {shape}。')
        check(prod(b)<=1024 and (c==1 or len(a)==1))
        a[0]=(a[0]+c-1)//c
        grid=[(v+u-1)//u for v,u in zip(a,b)]
        n=prod(b)*prod(grid);tail=prod((v-1)%u+1 for v,u in zip(a,b))
        return Result(name,f'末块有效 {tail}，总越界 {n-prod(a)}','text',f'{code}。网格 {grid}，共 {prod(grid)} 块。全网格启动 {n}，有效 {prod(a)}，越界 {n-prod(a)}。末块有效 {tail}，无效 {prod(b)-tail}。',(('末块有效',tail,'thread'),('启动数',n,'thread'),('越界数',n-prod(a),'thread'),('块数',prod(grid),'block')))
    if name in ('gather','traffic'):
        elem,sector=map(integer,args[:2])
        if name=='gather':
            check(len(args)==3);idx=values(args[2])
        else:
            start,stride,count=map(integer,args[2:]);check(0<count<=2048)
            idx=[start+i*stride for i in range(count)]
        a=cuda_sim.segments([i*elem for i in idx],elem,sector)
        summary=f'{a["sectors"]} 段，跨度 {a["span"]} B，有效率 {a["payload"]/a["actual"]:.4%}'
        return Result(name,summary,'text',f'{code}。段号范围 {a["first"]} 到 {a["last"]}，有效载荷 {a["payload"]} B，实际传输 {a["actual"]} B。{summary}。',(('段数',a['sectors'],'sector'),('跨度',a['span'],'bytes'),('传输量',a['actual'],'bytes'),('有效比例',F(a['payload'],a['actual']),'ratio')))
    if name=='simd':
        check(len(args)==3);w=integer(args[0]);v,t=map(values,args[1:])
        check(0<w<=128 and len(v)==len(t)and all(0<=x<=w for x in v)and min(t)>0)
        useful=sum(i*j for i,j in zip(v,t));issued=sum(j for i,j in zip(v,t)if i)*w
        check(issued>0)
        return end(F(useful,issued),'ratio',f'有效槽 {useful}，发射槽 {issued}，空闲 {issued-useful}，利用率如下。',(('有效槽',useful,''),('空闲槽',issued-useful,''),('发射槽',issued,'')))
    a=list(map(integer,args));check(a and min(a)>=0)
    if name=='bank':
        lanes,banks,stride=a;check(0<lanes<=1024)
        r=cuda_sim.bank_reads([i*stride for i in range(lanes)],banks)
        return end(r['depth'],'degree',f'同字读广播，占用 {r["touched"]} 个 bank，最大冲突度如下。')
    if name=='array':
        size,copies,*dims=a;check(dims and min(a)>0 and size<=64)
        return end(size*copies*sum(dims),'bytes',f'每份 {sum(dims)} 项 × {size} B × {copies} 份。')
    if name=='warp':
        blocks,threads,w=a;check(min(a)>0 and threads<=1024 and w<=128)
        per=(threads+w-1)//w;free=blocks*(per*w-threads)
        return Result(name,f'{blocks*per} 束，空槽 {free}','text',f'{code}。每块 ⌈{threads}/{w}⌉={per} 束，分配 {per*w} 个槽，共 {blocks*per} 束。空闲槽总数为 {blocks}×({per*w}−{threads})={free}。',(('空闲槽',free,''),('束数',blocks*per,'warp')))
    if name=='occupancy':
        check(len(a)==8,'需要8个参数。请核对资源上限、用量和束宽。')
        t,maxw,maxb,rpt,reg,smem,cap,w=a
        check(maxw>0 and bool(rpt)==bool(reg)and bool(smem)==bool(cap),'资源用量与上限需成对给出')
        check(w<=128 and w>0 and not w&(w-1),'束宽必须是合理的二次幂。')
        check(not smem or smem<=cap,'一块用量超过整个 SM，请统一共享内存单位后重算。')
        r=resource_table(t,maxw,None,maxb or None,reg or None,rpt or None,cap or None,smem or None,w)
        limits='、'.join(f'{k}允许{v}块'for k,v in r['limits'].items())
        return end(r['rate'],'ratio',f'每块 {(t+w-1)//w} 束。{limits}。取最小值 {r["blocks"]} 块，驻留 {r["warps"]}/{maxw} 束。',(('驻留块',r['blocks'],'block'),('驻留束',r['warps'],'warp')))
    raise ValueError('未知工具')
