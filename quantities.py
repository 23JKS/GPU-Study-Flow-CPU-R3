"""Unit-checked computations for explicit GPU parameters. Never evaluate source code."""
import math,re
from dataclasses import dataclass
from fractions import Fraction
import formula as f
import numeric_reader as nr

def one(s,*patterns):
    values={int(m[1]) for p in patterns for m in re.finditer(p,s) if len(m[1])<=10}
    return next(iter(values)) if len(values)==1 else None

def vec(s,pattern):
    found=set()
    for m in re.finditer(pattern+r'(?:的)?(?:为|是|=|:)?\(?(\d{1,6})[,x×*](\d{1,6})(?:[,x×*](\d{1,6}))?\)?',s):
        found.add(tuple(int(i)for i in m.groups()if i is not None))
    if len(found)!=1:return
    result=next(iter(found))
    if 0<min(result) and len(result)<=3:return result

def total(x):return math.prod(x)
def dim3(x):return tuple(x)+(1,)*(3-len(x))
def compact(x):return f.fmt(x)
def idx(x,dims):
    pos=0
    for v,w in reversed(list(zip(x,dims))):
        if not 0<=v<w:raise ValueError
        pos=pos*w+v
    return pos

def parse_launch(s):
    g=vec(s,r'(?:griddim|grid|网格(?:形状|大小|尺寸|维度)?)')
    b=vec(s,r'(?:blockdim|block|线程块(?:形状|大小|尺寸|维度)?|块形状|块大小|块尺寸)')
    if not b:
        t=one(s,r'(?:每个?(?:线程)?块|块大小|块长)(?:含有|含|有|为|使用|包含|启动|=)?(\d+)(?:个)?(?:线程|人)')
        if t:b=(t,)
    if not g:
        n=one(s,r'(?:网格共有|一共启动|启动|包含|网格含)(\d+)个?(?:线程)?块')
        if n:g=(n,)
    literal=re.search(r'<<<(\d+),(\d+)(?:,\d+)?>>>',s)
    if literal:g=(int(literal[1]),);b=(int(literal[2]),)
    if not b or total(b)>1024 or min(b)<1:return None,None
    return g,b

def tail(s):
    return re.split(r'[。;?]|请问|求出|则|试问|问[:：]',s.rstrip('。;?_.'))[-1]

def geometry(s,q,emit):
    g,b=parse_launch(s)
    if not b:return
    t=total(b)
    w=one(s,r'宽(?:度)?(?:为|=)?(\d+)',r'(?<![a-z])w=(\d+)')
    h=one(s,r'高(?:度)?(?:为|=)?(\d+)',r'(?<![a-z])h=(\d+)')
    if g and min(g)>0 and not re.search('网格步进|stride|调整|减半|每个?线程处理.*(?:次|项)|倍数',s):
        k=total(g);n=k*t;warps=k*f.ceil(t,32)
        table=f'网格 {g}，共 {k} 块，每块 {t} 人。总线程数 {k}×{t}={n}，按32线程一束算，每块独立取整，共 {warps} 束。'
        if not re.search('有效|无效|多余|越界|分歧|活跃|空闲|最后|号|浪费|编号|驻留|占用率',q):
            if re.search(r'(?:总共|共|总计|整个|所有|总|启动).{0,14}线程(?:数|总数|$|[^块束])|线程总数',q) and not re.search('线程块数|每个?块.{0,4}多少',q):
                emit('launch.total',n,table)
            if re.search('线程块总数|共.*个块|网格.*块数',q):emit('launch.blocks',k,table)
            if re.search('warp|线程束',q)and not re.search('每个?块|每个?线程块|尺寸|束宽|分支|调度',q) and '32' in s:emit('launch.warps',warps,table)
        if not re.search('变化|轮转|分块乘|递减',s):emit('launch',None,table)
    # Work out a rectangular clipping table independently of options.
    shape=vec(s,r'(?:图像尺寸|图像为|矩阵尺寸|体数据尺寸(?:\(x,y,z\))?|数据尺寸|逻辑尺寸|分辨率)')
    if not shape and w and h:shape=(w,h)
    if g or not shape or len(b)<2 or dim3(b)[2]>1 and len(shape)<3 or re.search('卷积|邻域|halo|分块矩阵|只算|降采样|转置',s):return
    if not re.search(r'每(?:个)?(?:有效)?线程.{0,8}(?:一|1|单)|一线程|一像素|一项|一个像素|一体素|一个体素',s):return
    if len(shape)==2 and len(b)==3 and b[2]==1:b=b[:2]
    if len(shape)!=len(b):return
    r=f.launch(shape,b)
    last=tuple((x-1)%y+1 for x,y in zip(shape,b))
    assert total(last)==r['tail']
    msg=f'逐轴上取整得到网格 {r["grid"]}。物理线程 {r["issued"]}，有效 {total(shape)}，越界 {r["waste"]}。末块有效范围 {last}，共 {r["tail"]} 人，尾块内活跃与越界并存的束为 {r["mixed"]}（按32人一束）。'
    pt=re.search(r'(?:坐标|体素|像素|数据点)(?:为|是)?\((\d+),(\d+)(?:,(\d+))?\)',s)
    if pt:
        point=tuple(int(x)for x in pt.groups()if x is not None)
        if len(point)==len(b) and all(a<d for a,d in zip(point,shape)):
            cell=tuple(a%d for a,d in zip(point,b));offset=idx(point,shape)
            msg+=f'坐标 {point} 所在块内的位置为 {cell}。从零计且按 x 最快紧密存放时元素偏移为 {offset}。'
    emit('clip',None,msg)

def row_major(s,q,emit):
    if not re.search(r'行主(?:序|要)|按行连续|逐行存储|连续行|每行.{0,15}(?:元素|项|个)',s):return
    if re.search('带填充|填充到|padding|pitch|列主序|按列存储|子矩阵|stride|转置|旋转|起始行|行距|三维',s):return
    w=one(s,r'每行(?:有|含|存放|包含)?(\d+)(?:个|项|列|元素|float|int)',r'(\d+)列',r'宽(?:度)?(?:为|是|=)?(\d+)',r'(?<![a-z])w=(\d+)')
    if not w:return
    k=one(s,r'(?:线性|一维|全局一维)(?:下标|编号|索引|位置|号)(?:为|是|等于|=)?(\d+)')
    if k is not None and not re.search('1开始|从1|起始为1|一基',s):
        i,j=divmod(k,w)
        msg=f'零基行主序下 {k}={i}×{w}+{j}，行号 {i}，列号 {j}。'
        if '列号' in q and '行号'not in q:emit('matrix.col',j,msg)
        if '行号' in q and '列号'not in q:emit('matrix.row',i,msg)
    m=re.search(r'(?:元素|下标|位置|坐标|行列号|索引)(?:为)?\((\d+),(\d+)\)',s)
    if m:i,j=map(int,m.groups())
    else:
        i=one(s,r'(?:行号|行索引|行下标|row)(?:为|=)?(\d+)',r'第(\d+)行')
        j=one(s,r'(?:列号|列索引|列下标|col)(?:为|=)?(\d+)',r'第(\d+)列')
    if i is None or j is None or j>=w or not re.search('零基|零开始|0起|0开始|起始下标为0|下标从0|下标为0|从第0',s):return
    n=i*w+j
    if re.search('字节偏移|偏移.*字节|偏移.*b$',q):
        size=one(s,r'每(?:元素|个元素|项)(?:占|为)?(\d+)(?:b|字节)')
        if not size and 'float' in s and 'double'not in s:size=4
        if size:emit('matrix.bytes',n*size,f'元素下标 {i}×{w}+{j}={n}，乘元素大小 {size} B 得 {n*size} B。','B')
    elif re.search(r'线性|偏移|一维',q):emit('matrix.index',n,f'行主序零基下标为 {i}×{w}+{j}={n}。')

def quantities(s,q,emit):
    if 'atomicadd'in s:
        v=one(s,r'初(?:始)?值[为:=是]*(\d+)')
        count=one(s,r'(\d+)个?线程(?:各|每|都|同时|分别)',r'(\d+)次(?:调用)?atomicadd')
        inc=one(s,r'atomicadd\([^,()]+,(\d+)\)',r'每次(?:增加|加上|加)(\d+)')
        if None not in (v,count,inc) and count>0 and not re.search('返回.*(?:可能|集合)|多个地址|初值.*-',s):
            y=v+inc*count
            msg=f'同址正向原子加共 {count} 次，终值为 {v}+{inc}×{count}={y}。返回的是旧值，最大返回值为 {y-inc}。'
            if re.search('最大|最高|最后',q) and re.search('旧值|返回',q):emit('atomic.max',y-inc,msg)
            elif '终值'in q or '最终值'in q:emit('atomic.final',y,msg)
    if '带宽' in s and re.search('至少|理论|耗时|时间|需要|用时',s) and not re.search(r'双向|重叠|延迟|额外.*开销|往返|启动时间|多个流|带宽利用率',s):
        sizes=re.findall(r'(?<![\d.])(\d+(?:\.\d+)?)([kmgt]i?b)(?!/|每秒|ps)',s)
        speeds=re.findall(r'(\d+(?:\.\d+)?)([kmgt]i?b)(?:/s|ps)',s)
        if len(sizes)==len(speeds)==1:
            def scale(m):
                v,unit=m;return Fraction(v)*(1024 if 'i'in unit else 1000)**(' kmgt'.index(unit[0]))
            if not scale(speeds[0]):return
            unit=re.search(r'(ms|μs|us|ns|毫秒|微秒|纳秒)(?![a-z])',q)
            if unit:
                u={'毫秒':'ms','微秒':'μs','纳秒':'ns','us':'μs'}.get(unit[1],unit[1])
                t=scale(sizes[0])/scale(speeds[0])*{'ms':1000,'μs':1000000,'ns':1000000000}[u]
                emit('transfer.time',t,f'计入单次载荷，时间 = 传输字节 / 每秒有效字节 = {compact(t)} {u}。',u)
    if re.search('扇区|事务',s) and re.search('字节占比|利用率|有效比例|载荷比例|传输效率',q):
        m=re.search(r'(\d+)个(\d+)(?:b|字节)扇区',s)
        l=one(s,r'(?:有效|有用|请求)(?:的)?(\d+)个?(?:float|元素|字)')
        size=one(s,r'(?:各|每项|每元素|每个元素)(?:占|为)?(\d+)(?:b|字节)')
        if m and l and size and '%'in q:
            payload=l*size;wire=int(m[1])*int(m[2])
            if 0<payload<=wire:
                x=Fraction(100*payload,wire)
                emit('sector.percent',x,f'有效字节为 {l}×{size}，传输 {wire} B，比例 {compact(x)}%。','%')

def resource(s,q,emit):
    if '寄存器'not in s or not re.search('驻留|占用率|occupancy|最多.*块|同时容纳',s):return
    if re.search('分区|预留|对齐到|取整到|向上取|粒度为|整倍数|分配单元|保留资源|轮换',s):return
    m=re.search(r'每(?:个)?(?:线程)?块(?!最多|上限|允许)',s)
    if not m:return
    head,req=s[:m.start()],s[m.start():]
    def resource_count(text,n):
        return one(text,r'(\d+)个?'+n,n+r'(?:数|总数|上限)?[=:为]+(\d+)')
    regs=resource_count(head,'寄存器'); max_t=resource_count(head,'线程(?!块|束)')
    max_b=resource_count(head,'(?:线程)?块')
    max_w=resource_count(head,'(?:warp|线程束|束)')
    threads=resource_count(req,'线程(?!块|束)')
    ts=one(req,r'每个?(?:线程)?块(?:大小|含有|有|中|含|使用)?(?:为|=)?(\d+)个?线程')
    if ts:threads=ts
    per=one(req,r'每(?:个)?(?:线程|人)(?:用|要|需|分配|使用|占用|需要|有)?(\d+)个?寄存器')
    sm=one(head,r'(\d+)ki?b')
    per_sm=re.findall(r'(\d+)ki?b',req)
    width=one(s,r'每(?:个)?(?:warp|束|线程束)(?:宽度)?(?:为|是|含)?(\d+)(?:人|个?线程)',r'(\d+)线程(?:/|每)(?:warp|束)') or 32
    if not (threads and per and regs and 1<=width<=128 and threads<=1024):return
    if not (max_w or max_t):return
    if '共享' in s and not (sm and per_sm):return
    if not (max_w and max_t):max_w=max_w or max_t//width
    if not max_w:return
    w=f.ceil(threads,width)
    def table(rmem):
        caps={'束':max_w//w,'寄存器':regs//(threads*per)}
        if max_t:caps['线程']=max_t//threads
        if max_b:caps['块']=max_b
        if rmem:caps['共享']=sm//rmem
        b=min(caps.values())
        assert b*w<=max_w and b*threads*per<=regs and (not rmem or b*rmem<=sm)
        return b,f'各自允许块数 {caps}，同时驻留 {b} 块，{b*w} 束，占用率 {b*w}/{max_w} = {compact(100*b*w/max_w)}%。'
    b,first=table(int(per_sm[0]) if per_sm else 0)
    text=f'每块 {threads} 人，{w} 束，用 {threads*per} 个寄存器。忽略额外粒度，'+first
    if len(per_sm)==2 and re.search(r'改|至|降|调|增',req):
        _,other=table(int(per_sm[1]));text+=f'改为 {per_sm[1]} KiB 后，'+other
    inv=one(req,r'(?:驻留|保留|容纳)(\d+)个?块')
    if inv and re.search('每线程寄存器|寄存器.*上限',req):text+=f'若其余约束允许，驻留 {inv} 块时寄存器上限为 ⌊{regs}/({inv}×{threads})⌋={regs//(inv*threads)} 个/线程。'
    emit('resource',None,text)
    if len(per_sm)<=1 and not re.search('改|如果|降至|提升|保留|调整|给定的|差|减少|增加',q):
        if re.search('最多.*块|驻留.*块数|允许驻留几块',q) and not inv:emit('resource.blocks',b,text)
        elif re.search('占用率|occupancy',q) and '%'in q:emit('resource.percent',Fraction(b*w*100,max_w),text,'%')

def performance(s,q,emit):
    # Explicit element-wise array computation only. Counts and units come from the statement.
    if not re.search(r'flop|计算吞吐|算术强度|有效带宽',s):return
    if re.search(r'共享|混合精度|缓存命中|交错读|稀疏',s):return
    n=one(s,r'(\d+)个(?:float|double|fp32|fp64|元素|数据)',r'(?<![a-z])n=(\d+)')
    w=one(s,r'每(?:项|个?元素|个?数据)(?:占|为)?(\d+)(?:b|字节)')
    if not w and 'double' in s:w=8
    if not w and re.search(r'float|fp32',s):w=4
    m=re.search(r'(?:核耗时|运行时间|执行时间|耗时|用时)(?:为|=)?(\d+(?:\.\d+)?)(μs|us|ms|ns|s)',s)
    if not (n and w and m):return
    t=Fraction(m[1])*dict(s=10**9,ms=10**6,us=1000,μs=1000,ns=1)[m[2]]
    if not t:return
    expr=re.search(r'([a-z]\w*)\[i\]=([a-z]\w*(?:\[i\])?(?:[+*-][a-z]\w*(?:\[i\])?){1,4})(?![a-z0-9\[\]*/+-])',s)
    if not expr:return
    rhs=expr[2]
    arity=rhs.count('[i]')
    ops=len(re.findall(r'[+*-]',rhs))
    if arity!=len(set(re.findall(r'(\w+)\[i\]',rhs))) or arity==0:return
    if '乘加计1' in s or '一次乘加为1'in s:return
    bytes_=n*(arity+1)*w;flop=n*ops
    why=f'按有效读写量、乘和加分别计数。每项读 {arity} 个数组元素、写 1 个，有 {ops} 次浮点运算。总字节 {n}×{arity+1}×{w}={bytes_} B，总运算 {flop} FLOP。强度 {Fraction(flop,bytes_)} FLOP/B。时间 {t} ns，按十进制带宽 {compact(bytes_/t)} GB/s，吞吐 {compact(flop/t)} GFLOP/s。'
    emit('performance',None,why)

def linear_stride(s,q,emit):
    if 'gridDim'.lower() not in s or 'blockdim' not in s:return
    g,b=parse_launch(s)
    if not g or not b or len(g)!=1 or len(b)!=1:return
    loop=re.search(r'for\((?:int|unsigned|size_t)?([a-z])=([a-z]+);\1<(\d+);\1\+=(?:griddim\.x\*blockdim\.x|blockdim\.x\*griddim\.x)\)',s)
    if not loop:return
    n=int(loop[3]);step=g[0]*b[0]
    if not 0<n<10**10 or not step:return
    if not re.search(r'全局.*(?:零基|线程号|下标)|线性线程|blockidx\.x\*blockdim\.x',s):return
    a,m=divmod(n,step)
    msg=f'步长为 {g[0]}×{b[0]}={step}，{n}={a}×{step}+{m}。前 {m} 人各处理 {a+1} 项，其余 {step-m} 人各处理 {a} 项。末元素由全局线程 {(n-1)%step} 写入。'
    loc=re.search(r'(?:第)?(?:块|block)(?:号|索引|编号|=|:)?(\d+)(?:的|,|中)?(?:线程|thread)(?:号|索引|编号|=|:)?(\d+)',s)
    if loc:
        block,t=map(int,loc.groups())
        if 0<=block<g[0] and 0<=t<b[0]:
            first=block*b[0]+t;span=range(first,n,step)
            if len(span)<=48:
                msg+=f'该线程全局号 {first}，对应下标 {list(span)}。'
                # Whitelist affine stores. No execution of arbitrary user code.
                pat=r'\w+\['+loop[1]+r'\]=(-?\d+)\*'+loop[1]+r'([+-]\d+)?(?=;|。|$)'
                formula=re.search(pat,s)
                if formula:
                    k=int(formula[1]);c=int(formula[2] or 0)
                    msg+=f'按仿射写入式得到 {[k*i+c for i in span]}。'
    emit('stride',None,msg)

def trace_issue(s,q,emit):
    if not re.search('分歧|发散|发射|活跃人数|真路|假路|槽位|通道槽',s):return
    w=one(s,r'每(?:个)?(?:线程束|束|warp)(?:宽度|宽|大小|含)?(?:是|为|=)?(\d+)(?:人|线程|个线程|个lane)',r'(\d+)线程的?warp',r'束宽(?:是|为|=)?(\d+)')
    if not w or w>128:return
    l=one(s,r'(?:真路|真路径|真分支|then)(?:长|有|长度|执行|需|共|为)*(\d+)条')
    h=one(s,r'(?:假路|假路径|假分支|else|否则)(?:长|有|长度|执行|需|共|为)*(\d+)条')
    shape=vec(s,r'(?:线程块|块)(?:形状|大小|尺寸)?')
    if shape and total(shape)<=1024 and len(shape)==2:
        x,y=shape
        m=re.search(r'threadidx\.x<(\d+)(?:时|则|执行|真路|分支)*(\d+)条',s)
        if m and h:
            lim,l=map(int,m.groups());packets=[]
            for i in range(0,x*y,w):
                ns=list(range(i,min(i+w,x*y)))
                n=sum(t%x<lim for t in ns)
                packets.append((n,len(ns)-n))
            issue=sum((l if a else 0)+(h if b else 0)for a,b in packets)
            used=sum(l*a+h*b for a,b in packets)
            empty=w*issue-used;divergent=sum(a>0 and b>0 for a,b in packets)
            if not issue:return
            msg=f'按线性号取模 {x} 还原 x 坐标。每束（真，假）人数依次为 {packets[:48]}。分歧束数 {divergent}，非空路径共发射 {issue} 条，按空槽计入分母为 {used}/{w*issue}={compact(100*used/(w*issue))}%，空槽 {empty}。'
            emit('branches',None,msg)
    hits=re.search(r'真(?:路|路径|分支)(?:活跃)?人数(?:分别|依次)?[为:=]*([\d、,]+)',s)
    if not hits or not l or not h:return
    xs=[int(i) for i in re.findall(r'\d+',hits[1])]
    if not xs or len(xs)>128 or any(i>w for i in xs) or '不满' in s:return
    cost=sum(l*(i>0)+h*(i<w)for i in xs)
    tt=sum(xs);ff=w*len(xs)-tt
    msg=f'按每束为满束计算，真路 {tt} 人，假路 {ff} 人。原非空路径发射 {cost} 次，理想重组需 {f.ceil(tt,w)} 个真束和 {f.ceil(ff,w)} 个假束。'
    new=f.ceil(tt,w)*l+f.ceil(ff,w)*h
    msg+=f'理想重组后共发射 {new} 次。'
    overhead=one(s,r'(?:开销|恢复|压缩|重组)(?:额外|另|需|花|共|合计|耗|为|=|消耗)*(\d+)拍')
    if overhead is not None and new:
        msg+=f'计入 {overhead} 拍重组开销时，速度比为 {cost}/({new}+{overhead})={compact(cost/(new+overhead))}。'
    emit('repack',None,msg)

def solve(d):
    s=f.norm(d['stem']+'\n'+d['shared'])
    if len(s)>6500 or re.search(r'\d{11}',s):return None,[]
    q=tail(s)
    candidates=[];hints=[]
    def emit(tag,val,evidence,unit=''):
        if evidence not in hints:hints.append(evidence)
        if val is not None:candidates.append((tag,val,evidence,unit))
    for solver in (geometry,row_major,quantities,resource,performance,linear_stride,trace_issue,transfers,branch_factor,capacity):
        try:solver(s,q,emit)
        except (ValueError,ArithmeticError,IndexError):continue
    explicit=bool(re.search('【填空】|填空题',d['q'][:12]))
    if len({(x[1],x[3])for x in candidates})!=1 or not (explicit or d['p']) or re.search(r'未给出|不正确|不可能|错误的|分别|多种|哪几|下限和上限|修改后|近似取|保留.*位|倍数变化',q):
        return None,hints
    tag,x,proof,unit=candidates[0]
    if d['p']:
        options=nr.targets(d)
        if options and (not options[1] or not unit or options[1]==unit) and x in options[0]:
            return (options[0][x],proof,tag),hints
    elif explicit and len(re.findall(r'_{2,}',s))<=1 and float(x).is_integer():
        return (str(int(x)),proof,tag),hints
    return None,hints

def transfers(s,q,emit):
    if not re.search(r'字节|偏移|传输|拷贝|搬运|加载|读取|下标',s):return
    # Contiguous one-dimensional allocation/copy in units of one typed element.
    if re.search(r'cuda(?:malloc|memcpy)|主机.{0,5}设备|设备.{0,5}主机',s) and not re.search(r'多维|二维|行距|pitch|向量化|首地址|对齐|分段|异步|补齐|下标|访问|结构体',s):
        n=one(s,r'(\d+)个(?:float|int|double|half|元素)',r'长(?:度)?[为:=]*(\d+)')
        w=one(s,r'每(?:项|个元素|个数)(?:占|为)?(\d+)(?:字节|b)')
        if not w and len(set(re.findall(r'float|int|double|half',s)))==1:
            w={'int':4,'float':4,'double':8,'half':2}[re.search(r'float|int|double|half',s)[0]]
        if n and w and re.search('第三个?参数|字节数|多少字节',q):
            emit('array.payload',n*w,f'连续 {n} 项，每项 {w} B，所需载荷 {n}×{w}={n*w} B。','B')
    if re.search('行距|pitch',s) and re.search('像素|元素',s):
        pitch=one(s,r'(?:pitch|(?:字节)?行距)(?:为|=|是|:)?(\d+)')
        ch=one(s,r'(\d+)个\d+位通道',r'(\d+)通道')
        bits=one(s,r'(\d+)位通道',r'每通道(\d+)位')
        item=one(s,r'每(?:元素|项|个元素|个像素)(?:为|占)?(\d+)(?:b|字节)')
        if ch and bits and bits%8==0:item=ch*bits//8
        if pitch and item and pitch%item==0 and re.search('跨行|相邻两行|行距相当|每行.*(?:容纳|等价)',q):
            emit('pitch.width',pitch//item,f'行距以字节给出，单位元素长度 {item} B，相邻行首相差 {pitch}/{item}={pitch//item} 个元素。')

def branch_factor(s,q,emit):
    if not re.search(r'warp|线程束|每束|束宽',s):return
    # Width is taken from the question only. No cross-architecture defaults.
    w=one(s,r'(?:warp|线程束|每束|束宽)(?:宽度|宽|大小|含)?(?:为|是|=|:)?(\d+)(?:个?线程|人|个?lane|个?槽|[。,])',r'(\d+)(?:个?线程|lane)的?warp')
    if not w or w>128:return
    n=one(s,r'(\d+)个?线程(?:组成|构成|的?块|的?线程块)',r'每个?(?:线程)?块(?:有|为|含|包含)?(\d+)个?线程')
    if n and re.search('每块|单个?块|一个线程块',q) and not re.search('总共|分支|分歧|跨块|每个?线程[要需]|重组|活跃人数|约束|共享内存|寄存器',s):
        wc=f.ceil(n,w)
        why=f'每块独立分束，共 ⌈{n}/{w}⌉={wc} 束，最后一束有 {n-(wc-1)*w} 个真实线程。'
        if re.search(r'束数|warp数|多少个?warp|多少个?线程束',q):
            emit('block.warp',wc,why)
    # Bitmaps: popcount is independent of the direction used for lane numbering.
    masks=re.findall(r'0x[0-9a-f]+|0b[01]+',s)
    if len(masks)==1 and re.search(r'掩码|mask|活跃位',s) and re.search(r'活跃.*(?:几个|人数|数量|多少)|多少.*活跃',q) and not re.search(r'反转|关闭|屏蔽|之后|执行后|进行|移动|翻转|分支|按位',s):
        num=int(masks[0],0)
        if num.bit_length()<=w:
            emit('popcount',num.bit_count(),f'{masks[0]} 的二进制表示有 {num.bit_count()} 个1位。')

def capacity(s,q,emit):
    # Shared-memory occupancy when explicitly the sole constraint.
    if re.search(r'仅[按看由受]|只[按看受由]|只考虑|仅考虑',s) and re.search('共享内存|共享存储',s):
        m=re.search(r'每个?(?:线程)?块',s)
        if m and not re.search(r'寄存器|取整到|再增加|改为|两种|分配粒度|静态.*动态',s):
            def amount(u):
                pairs=re.findall(r'(\d+)(kib|kb|b|字节)',u)
                if len(pairs)==1:
                    n,unit=pairs[0];return int(n),unit
            a=amount(s[:m.start()]);b=amount(s[m.end():])
            if a and b and a[1]==b[1] and b[0] and re.search('几块|多少.*块|最多.*块|块数|容纳.*块|同时驻留',q):
                emit('smem.limit',a[0]//b[0],f'仅按共享内存，同单位的容量整除每块用量，⌊{a[0]}/{b[0]}⌋={a[0]//b[0]}。')
    if re.search(r'共享|shared',s) and re.search(r'字节数|占用多少字节|需要多少字节|多少个?b[?。]?$',q):
        arrays=re.findall(r'(?:__shared__)?(float|int|double|half)\s*[a-zA-Z_]\w*(\[\d+\](?:\[\d+\])*)',s)
        if len(arrays)==1 and not re.search('padding|补|额外|另有|两个|两份|对齐|每线程|字节数.*差|动态|总线|带宽|全局|bank',q):
            kind,dims=arrays[0];ns=[int(x)for x in re.findall(r'\d+',dims)]
            if len(ns)>3 or not all(ns):return
            size={'int':4,'float':4,'double':8,'half':2}[kind]
            emit('smem.array',math.prod(ns)*size,f'{kind} 数组的维度为 {ns}，每元素 {size} B，共 {math.prod(ns)*size} B。','B')
