"""Typed GPU course calculators. Derive quantities without looking at answer options."""
import math,re,unicodedata,struct
from collections import Counter
from itertools import product
from fractions import Fraction

def fmt(x):return f'{float(x):.10g}'
def norm(s):
    s=re.sub(r'(\d+)([⁰¹²³⁴⁵⁶⁷⁸⁹]+)',lambda m:m[1]+'^'+unicodedata.normalize('NFKC',m[2]),s)
    s=re.sub(r'(?<=\d),(?=\d{3}(?:\D|$))','',s)
    return re.sub(r'\s+','',unicodedata.normalize('NFKC',s).lower()).replace('−','-')
def one(s,*pats):
    vals={int(m[1]) for p in pats for m in re.finditer(p,s) if len(m[1])<11}
    return next(iter(vals)) if len(vals)==1 else None
def ceil(n,d):return (n+d-1)//d
def launch(shape,block,warp=32):
    if len(shape)!=len(block) or min(*shape,*block,warp)<=0 or math.prod(block)>1024:raise ValueError
    grid=[ceil(a,b) for a,b in zip(shape,block)]
    last=[n-(g-1)*b for n,g,b in zip(shape,grid,block)]
    valid=math.prod(shape);issued=math.prod(grid)*math.prod(block)
    mask=[all(t<a for t,a in zip(x,last[::-1])) for x in product(*(range(n) for n in block[::-1]))]
    mixed=sum(0<sum(mask[i:i+warp])<len(mask[i:i+warp]) for i in range(0,len(mask),warp))
    return dict(grid=tuple(grid),blocks=math.prod(grid),issued=issued,valid=valid,waste=issued-valid,
        tail=math.prod(last),tail_waste=math.prod(block)-math.prod(last),mixed=mixed,warps=math.prod(grid)*ceil(math.prod(block),warp))
def limits(threads,regs,shared,maxthreads,maxregs,maxshared,maxblocks,maxwarps,width=32):
    w=ceil(threads,width)
    counts=(maxthreads//threads,maxwarps//w,maxregs//(regs*threads),maxshared//shared,maxblocks)
    b=min(counts)
    return counts,b,Fraction(w*b,maxwarps)
def banks(words,b):
    freq=Counter(n%b for n in set(words))
    return len(set(words)),len(freq),max(freq.values())
def traffic(items,item=4,sector=32,offset=0):
    if min(item,sector)<1 or item>16 or not items:raise ValueError
    seg={(offset+j*item+k)//sector for j in items for k in range(item)}
    total=len(seg)*sector
    return min(seg),max(seg),len(seg),total,Fraction(len(set(items))*item,total)
def fp32(x):
    return struct.unpack('<f',struct.pack('<f',x))[0]
def stage_times(times,n):
    start=0;arr=[];period=0
    for t in times:
        period=max(period,t)
        end=start+t+(n-1)*period
        arr.append((end-t,end))
        start+=t
    return arr
def scalar(s):
    v=norm(s).strip('。'+chr(96))
    m=re.fullmatch(r'([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)(?:/(\d+))?(%|[kmgt]?i?b|ms|ns|us|微秒|毫秒|字节|次|路|个|块|拍|条|个线程块|个线程|线程|个warp|轮|项|个字节|个元素|个扇区|gb/s|gflop/s)?',v)
    if not m or len(m[1])>24 or m[2]=='0':return
    x=float(m[1])/int(m[2] or 1)
    if math.isfinite(x):return x,m[3] or ''
def match(p,value,unit=""):
    if not p or p['multiple'] or p['selectFalse']:return ''
    hits=[]
    for opt in p['options']:
        v=scalar(opt['text'])
        if v is None:continue
        y,u=v
        if unit and u and u!=unit:continue
        if math.isclose(float(value),y,rel_tol=1e-6,abs_tol=1e-8) or (abs(y)>1 and round(float(value),2)==y):
            hits.append(opt['letter'])
    return hits[0] if len(hits)==1 else ''
def dims(s,pat):
    m=re.search(pat+r'[:=为是取]*\(?(\d+)[×x*,](\d+)(?:[×x*,](\d+))?',s)
    if m:return tuple(int(i) for i in m.groups() if i)
def derive(raw):
    s=norm(raw)
    result=[];facts=[]
    def fact(t):
        if t not in facts:facts.append(t)
    def have(x,t,unit=''):
        fact(t)
        result.append((x,t,unit))
    goal=re.split('[。;?]',s.rstrip('。;?_'))[-1]
    goal=re.split(r'(?:则|问|求出|请计算)',goal)[-1]
    if len(s)>12000 or re.search(r'\d{13}',s):return [],[]
    if re.search(r'线程|网格|块形状|blockdim|线程块',s):
        n=one(s,r'(?:长度|总元素数|元素总数|数据量|规模|(?<![a-z])n)[为:=是]*([0-9]+)',r'(\d+)(?:个)?(?:元素|数据项|像素|个数值|项数据)')
        b=one(s,r'每(?:个)?(?:线程)?块(?:大小|内|启动|使用|含|包含|设置)?[为:=是]*(\d+)(?:个)?(?:线程|人|threads?)',r'(?:blockdim\.x|blocksize|块大小|每块线程数|每个线程块大小)[为:=是]*(\d+)',r'(\d+)个?线程(?:组成一块|一块|/块)')
        w=one(s,r'宽(?:度)?[为:=是]*(\d+)')
        h=one(s,r'高(?:度)?[为:=是]*(\d+)')
        shape=dims(s,r'(?:图像大小|图像尺寸|矩阵大小|尺寸(?:\(x,y,z\))?|分辨率|图像|矩阵|大小为|数据规模)')
        if not shape and w and h:shape=(w,h)
        if not shape and re.search(r'\d+[×x]\d+的?(?:图像|矩阵|像素)',s):shape=dims(s,r'(?=\d+[×x])')
        block=dims(s,r'(?:blockdim|块形状|块大小|块尺寸|线程块大小|线程块尺寸|线程块|每个块|块)')
        if not block and '线程块' in s:
            z=re.search(r'(\d+)[×x](\d+)的?线程块',s)
            if z:block=tuple(map(int,z.groups()))
        if not shape and n and b and not re.search(r'每线程(?:处理|负责|计算)[2-9]|网格步进|每隔|相邻两|stride|对半',s):shape=(n,);block=(b,)
        if shape and block and len(shape)==len(block) and min(*shape,*block)>0 and math.prod(block)<=1024 and not re.search('三角|半径|分块矩阵|卷积|归约|重叠',s):
            r=launch(shape,block)
            msg=f'每线程一项时，网格{r["grid"]}，共{r["blocks"]}块，发出{r["issued"]}线程，有效{r["valid"]}，越界{r["waste"]}。末块有效{r["tail"]}，无效{r["tail_waste"]}。按32线程一束共{r["warps"]}束，末块混合束{r["mixed"]}。'
            fact(msg)
            end=re.search(r'(?:最后|末尾|末块|最末|尾块|右下)',goal)
            invalid=re.search(r'无效|越界|闲置|空闲|多余|不工作|不执行|不参与|不做',goal)
            if re.search('利用率|占比|比例',goal):pass
            elif re.search('warp|线程束',goal) and re.search('总|共|多少',goal) and not end:have(r['warps'],msg)
            elif invalid:have(r['tail_waste' if end else 'waste'],msg)
            elif end and re.search('有效|实际|处理|参与',goal):have(r['tail'],msg)
            elif re.search('总线程|总共.*线程|共启动.*线程|线程总数|发出.*线程',goal):have(r['issued'],msg)
            elif re.search(r'块数|多少个?(?:block|线程块|块)|线程块数量|最少.*线程块|griddim\.x|线程块总数',goal) and not end:have(r['blocks'],msg)
    if 'atomicadd' in s:
        initial=one(s,r'初(?:始)?值[为是:=]*(\d+)')
        calls=one(s,r'(\d+)次(?:调用)?atomicadd')
        inc=one(s,r'每次(?:增加|加上|加|增量)(\d+)')
        if None not in (initial,calls,inc) and calls>0:
            final=initial+calls*inc
            msg=f'原子加返回更新前的值，末次旧值{final-inc}，完成后为{final}。'
            if re.search('最大|末次|最后一次',goal) and re.search('返回|旧值',goal):have(final-inc,msg)
            elif re.search('最终|结束后',goal):have(final,msg)
            else:fact(msg)
    if re.search(r'槽|活跃人数|活跃线程数',s):
        width=one(s,r'(\d+)个?槽的?束',r'宽(?:度)?[为是:=]*(\d+)',r'(\d+)线程(?:的)?warp')
        m=re.search(r'(?:各轮|每轮|各次)?活跃(?:人数|线程数)(?:依次|分别)?[为是:=]*([\d、,]+)',s)
        if width and m:
            nums=[int(v)for v in re.findall(r'\d+',m[1])]
            if len(nums)>1 and min(nums)>=0 and max(nums)<=width:
                total=width*len(nums);unused=total-sum(nums)
                msg=f'每轮发射指令数相同时，活跃槽{sum(nums)}，总槽{total}，空槽{unused}。'
                if re.search('未用|浪费|空闲|无效',goal) and not re.search('比例|率',goal):have(unused,msg)
                else:fact(msg)
    if 'bank' in s or '存储体' in s:
        count=one(s,r'(\d+)个?(?:单读口|单端口|独立)?(?:bank|存储体)',r'(?:模|取模|除以)(\d+)')
        lanes=one(s,r'(\d+)个?线程(?:分别|同时|依次|各|读取|访问)',r'(\d+)线程的?(?:warp|线程束)')
        if not lanes and re.search('完整.*(?:warp|束)|满束',s):lanes=32
        arr=dims(s.replace('][','×'),r'[a-z_][a-z_0-9]*\[')
        expr=re.search(r'(?:字下标|字地址|索引|下标)[为:=是]*(?:(\d+)\+)?(\d+)\*?(?:t|i|lane)',s)
        stride=one(s,r'(?:步长|跨距|步幅|stride)[为:=是]*(\d+)(?:个)?(?:字|元素|float|word)')
        words=None
        if count and lanes and lanes<=1024:
            arg=re.search(r'\[(?:t|i|l|lane|threadidx\.x)(?:/(\d+))?\]\[(\d+)\]',s)
            if expr: words=[int(expr[1]or 0)+i*int(expr[2]) for i in range(lanes)]
            elif arr and arg:
                div=int(arg[1] or 1)
                if div:words=[(i//div)*arr[1]+int(arg[2]) for i in range(lanes)]
            elif stride and '字节' not in s:words=[i*stride for i in range(lanes)]
            if words and not re.search('double|64位字|写入同一',s):
                unique,used,mx=banks(words,count)
                msg=f'按字号模{count}映射、同字读广播，共{unique}个不同字，使用{used}个bank，最大同bank不同字数为{mx}，单口至少{mx}轮。'
                fact(msg)
                if not re.search('修改|改为|改成|如果|若将|填充后',goal):
                    if re.search('冲突度|几路|最少.*轮|多少路|多少次|几次',goal):have(mx,msg)
                    elif re.search('多少个?bank|bank数',goal):have(used,msg)
    if re.search('扇区|合并访存|事务|全局内存',s):
        m=re.search(r'\[(?:(\d+)\+)?(\d+)\*?(?:t|l|i|lane|threadidx\.x)(?:\+(\d+))?\]',s)
        ran=re.search(r'lane(\d+)(?:至|到|~|-)(\d+)',s)
        if not ran and re.search(r'完整.*warp|满warp|32个?线程|32个?lane|32线程warp',s):lo,hi=0,31
        elif ran:lo,hi=map(int,ran.groups())
        else:lo,hi=0,-1
        width=one(s,r'(\d+)(?:b|字节)(?:的)?(?:扇区|事务|段)')
        size=one(s,r'(?:float|每个?元素|每项)(?:为|占|大小为)?(\d+)(?:字节|b)')
        if not size and 'float'in s:size=4
        if m and width and size and 0<=lo<=hi<128 and '对齐'in s and '未对齐'not in s:
            els=[int(m[1] or 0)+int(m[2])*i+int(m[3] or 0)for i in range(lo,hi+1)]
            a,b,n,num,ratio=traffic(els,size,width)
            msg=f'首末元素{els[0]}、{els[-1]}，覆盖扇区{a}至{b}中{n}个不同扇区，读取{num}字节，有效字节占{fmt(100*ratio)}%。'
            fact(msg)
            if not re.search('改变|改为|变为|改成',goal):
                if re.search('扇区数|事务数|多少个?扇区',goal):have(n,msg)
                elif re.search('读取.*字节|传输.*字节',goal):have(num,msg)
    if 'softmax' in s and re.search('二次幂|2的幂',s):
        n=one(s,r'(\d+)个?(?:有限)?(?:fp32|float|元素|数值)',r'行长(?:度)?[为:=]*(\d+)')
        if n and '最小' in s:
            width=1<<(n-1).bit_length()
            fact(f'最小块长{width}，无效{width-n}处。无效位置在max和exp前用负无穷，取m=max(x)，用exp(x-m)归一化，写回只覆盖有效位置。FP32一读一写共{8*n}字节。')
    if 'r2c' in s:
        n=one(s,r'长度[为是:=]*(\d+)');batch=one(s,r'(\d+)个长度',r'批量[为:=]*(\d+)')
        if n:
            c=n//2+1
            msg=f'实序列频谱共轭对称，每组存{c}个非冗余复数，常规原地布局至少{2*c}个实数槽。'
            if batch and re.search('实数4b|float|单精度|fp32',s):msg+=f'共输出{8*c*batch}字节，额外{4*(2*c-n)*batch}字节。'
            fact(msg)
    if '2^' in s and re.search('最近偶数|fadd_rn|单精度|fp32|binary32',s):
        m=re.search(r'([a-z])=2\^(\d+)[,、]([a-z])=(-?\d+)[,、]([a-z])=-2\^(\d+)',s)
        if m and 0<int(m[2])<120 and m[2]==m[6]:
            a=2**int(m[2]);b=int(m[4]);c=-a
            ab=fp32(a+b);bc=fp32(b+c)
            fact(f'逐步FP32舍入，上方间距{fmt(2**(int(m[2])-23))}，下一数{fmt(a+2**(int(m[2])-23))}。前两项和{fmt(ab)}，后两项和{fmt(bc)}，左结合{fmt(fp32(ab+c))}，右结合{fmt(fp32(a+bc))}。归约树改变会改变舍入。')
    if re.search('流水|引擎|上传|回传',s):
        times=[one(s,p+r'(?:各需|需要|耗时|花费|为|需)?(\d+)ms')for p in [r'(?:上传|h2d)',r'(?:计算|执行|核函数)',r'(?:回传|下载|d2h)']]
        n=one(s,r'(\d+)(?:个)?(?:等长)?(?:分片|批|块数据|批次)')
        if not n:
            m=re.search(r'([一二三四五六七八九十])批',s)
            if m:n='一二三四五六七八九十'.index(m[1])+1
        if n and all(times) and re.search('独立|单独',s):
            timing=stage_times(times,n);serial=sum(times)*n;total=timing[-1][1]
            fact(f'独立引擎无额外开销，首批{sum(times)}ms，间隔{max(times)}ms，末批各阶段起止{timing}ms，共{total}ms，串行{serial}ms，加速{serial/total:.5g}倍。若双向拷贝共用引擎，稳态间隔至少{max(times[0]+times[2],times[1])}ms。')
    if '寄存器' in s and '共享' in s and ('占用' in s or '驻留' in s):
        parts=re.split('每个?(?:线程)?块',s,maxsplit=1)
        if len(parts)==2:
            cap,req=parts
            def res(rx,q):return one(q,r'(\d+)个?'+rx,rx+r'(?:上限|数)?[=:为]+(\d+)')
            t=one(req,r'(\d+)个?线程(?!块)')
            rg=res('寄存器',req)
            sm=one(req,r'(\d+)ki?b',r'共享(?:内存)?[为:=]*(\d+)ki?b')
            mt=res('线程(?!块)',cap)
            mr=res('寄存器',cap)
            ms=one(cap,r'(\d+)ki?b')
            mb=res('(?:线程)?块',cap)
            mw=res('(?:线程束|束|warp)',cap)
            if not mw and mt:mw=mt//32
            if all([t,rg,sm,mt,mr,ms,mb,mw]):
                c,num,rate=limits(t,rg,sm,mt,mr,ms,mb,mw)
                msg=f'按32线程一束且不计粒度，线程、束、寄存器、共享、硬件块数上限为{c}，同时驻留{num}块，占用率{fmt(rate*100)}%。'
                fact(msg)
                if re.search('多少.*块|最大驻留块数',goal) and not re.search('改|变|增加|减少',goal):have(num,msg)
    return result,facts

def calculate(d):
    text=d['stem']+'\n'+d['shared']
    try:decisions,facts=derive(text)
    except (ZeroDivisionError,OverflowError,ValueError):return None,[]
    if len(set(x[0] for x in decisions))!=1 or re.search(r'不正确|错误的是|不可能|变化率|相差多少',text):
        return None,facts
    val,msg,unit=decisions[0]
    if d['p']:
        pick=match(d['p'],val,unit)
        if pick:return (pick,msg),facts
    elif '填空' in d['q'] and len(re.findall('_{2,}',text))<=1:
        return (fmt(val),msg),facts
    return None,facts
