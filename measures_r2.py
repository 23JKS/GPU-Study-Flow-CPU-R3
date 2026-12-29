"""Independent finite arithmetic. Recognize dimensions, not option labels. Reject unclear variants."""
import math,re,unicodedata
from fractions import Fraction
from collections import Counter
from numeric_reader import scalar

def clean(s):
    s=unicodedata.normalize('NFKC',s).lower().replace('×','x').replace('−','-')
    if not re.search(r'[\[\]{}]',s):s=re.sub(r'(?<=\d),(?=\d{3}\b)','',s)
    return re.sub(r'\s+',' ',s).strip()
def one(s,*patterns):
    vals={int(m[1])for pat in patterns for m in re.finditer(pat,s)if m[1]}
    return vals.pop() if len(vals)==1 else None
def dims(s,pat):
    pairs={tuple(map(int,m.groups()))for m in re.finditer(pat,s)}
    return pairs.pop()if len(pairs)==1 else None
def positive(*a):
    if not all(type(i)is int and 0<i<=10**8 for i in a):raise ValueError
def ceil(n,k):return (n+k-1)//k

def occupancy(t,cap,blocks,warp=32,regs=None,shared=None):
    positive(t,cap,blocks,warp)
    constraints=[blocks,cap//t]
    for pair in (regs,shared):
        if pair:
            positive(*pair)
            constraints.append(pair[0]//pair[1])
    n=min(constraints)
    return (n,t*n,ceil(t,warp)*n)

def window(out,mask,step=(1,1),dilate=(1,1)):
    positive(*out,*mask,*step,*dilate)
    shape=tuple((o-1)*s+(m-1)*d+1 for o,m,s,d in zip(out,mask,step,dilate,strict=True))
    count=math.prod(shape)
    return shape,count,count-math.prod(out),Fraction(math.prod(out)*math.prod(mask),count)

def gemm(m,n,k,tm,tn,tk):
    positive(m,n,k,tm,tn,tk)
    gy,gx,rounds=ceil(m,tm),ceil(n,tn),ceil(k,tk)
    return dict(grid=(gx,gy),blocks=gy*gx,phases=rounds,calc=m*n*k,launched=gy*gx*tm*tn,
                scratch=(tm+tn)*tk,inputs=m*k*gx+k*n*gy)

def stencil1(data,taps,mode,reverse):
    positive(len(data),len(taps))
    if len(taps)>len(data) or len(taps)%2==0 or max(len(taps),len(data))>256:raise ValueError
    pad={'same':len(taps)//2,'valid':0,'full':len(taps)-1}[mode]
    padded=[0]*pad+list(data)+[0]*pad
    kernel=list(reversed(taps))if reverse else list(taps)
    return [sum(x*y for x,y in zip(padded[i:i+len(taps)],kernel))for i in range(len(padded)-len(taps)+1)]

def simt(groups,width,latency):
    """Count useful lane slots and issue cycles under serialized nonempty paths."""
    positive(width,*latency)
    if any(sum(g)!=width or min(g)<0 or len(g)!=len(latency)for g in groups):raise ValueError
    useful=sum(sum(a*b for a,b in zip(g,latency))for g in groups)
    issued=sum(sum(b for a,b in zip(g,latency)if a)for g in groups)
    return issued,useful,issued*width-useful,Fraction(useful,width*issued)
def power(s):
    t=re.search(r'(\d+)\s*(?:kib|kb|兆字节|mb|mib|字节|bytes?)',s)
    if not t:return
    return int(t[1])*(1048576 if re.search('mi?b|兆',t[0])else 1024 if 'k'in t[0]else 1)

def limits(s,q,p,add):
    if not re.search(r'\bsm\b|multiprocessor|流多处理器|每个?sm',s):return
    cap=one(s,r'(\d+)\s*(?:个)?(?:threads|线程)(?!块)\s*(?:per sm|/sm|同时驻留)',r'(?:up to|at most|max(?:imum)?(?: of)?|至多|最多(?:可)?(?:驻留|容纳)?)\s*(\d+)\s*(?:threads|个?线程)(?!块)',r'(?:max threads per sm|线程(?:数)?上限)\s*(?:为|[:=])\s*(\d+)')
    slots=one(s,r'(\d+)\s*(?:thread )?blocks\s*(?:per sm|/sm)',r'(?:up to|at most|max(?:imum)?(?: of)?|至多|最多(?:可)?(?:驻留|容纳)?)\s*(\d+)\s*(?:(?:thread )?blocks|个?(?:线程)?块)',r'(?:max blocks per sm|块数上限)\s*(?:为|[:=])\s*(\d+)')
    if not (cap and slots) or slots>=cap:return
    if re.search('register|寄存器|shared memory|共享存储|共享内存|分配粒度|granular|cooperative|每块最多|maximum block size',s):return
    width=one(s,r'warp\s*(?:size|width|宽|大小)\s*(?:of|is|=|:|为)?\s*(\d+)',r'(\d+)\s*threads per warp')or 32
    if re.search("best|most|highest|maximize|最高|最大化|最优|最大占用|最多活跃",q) and re.search(r'occupancy|utilization|驻留|占用率|利用率',q):
        if not re.search(r'block size|threads per block|块大小|每块线程|块尺寸|线程块大小',q):return
        vals=[]
        for o in p['options']:
            m=re.fullmatch(r'(\d+)\s*(?:threads|个?线程)?',clean(o['text']))
            if not m or not 0<int(m[1])<=min(cap,1024):return
            vals.append(int(m[1]))
        if len(set(vals))!=len(vals)or any(t%width for t in vals):return
        m={t:occupancy(t,cap,slots,width)[1]for t in vals}
        best=max(m.values())
        hits=[t for t in vals if m[t]==best]
        why=f'每 SM 驻留数=min({slots},floor({cap}/块长))×块长。块长对应的线程数 {m}。'
        add('occupancy',hits[0]if len(hits)==1 else None,why)
        return
    t=one(s,r'(\d+)\s*(?:threads per block|threads/block|个?线程/块)',r'(?:block size|每块|每个线程块)\s*(?:of|is|=|为|有)?\s*(\d+)(?:\s*threads|\s*个?线程)')
    if not t or t>1024:return
    nb,nt,nw=occupancy(t,cap,slots,width)
    add('resident',None,f'仅按线程与块数约束，min({slots},floor({cap}/{t}))={nb} 块，{nt} 个线程，按束宽 {width} 得 {nw} 束。')

def spatial(s,q,p,add):
    if not re.search('conv|stencil|卷积|邻域|halo|滤波',s):return
    if re.search(r'3d|三维|depthwise|转置卷积|circular|周期|边界块|corner|edge tile|最后一块|padding=[1-9]',s):return
    shape=dims(s,r'(\d+)\s*x\s*(\d+)\s*(?:个?输出|output tile|tile of output)') or dims(s,r'(?:输出(?:块|区域|分块|tile)|output tile)(?: size| of| is|尺寸|大小|为|=|:| )*\s*(\d+)\s*x\s*(\d+)')
    square=one(s,r'output tile[^,.;]{0,60}?square[^,.;]{0,18}?(\d+)\s*(?:elements?|pixels?)',r'output tile(?: width)?(?: is| of|=|:| )*(\d+)\s*(?:on each side|per side)')
    if not shape and square:shape=(square,)*2
    filt=dims(s,r'(?:mask|filter|kernel|卷积核|掩码)(?:size|尺寸|大小|为|是|is|of|=|:| )*(\d+)\s*x\s*(\d+)') or dims(s,r'(\d+)\s*x\s*(\d+)\s*(?:mask|filter|convolution kernel|卷积核|模板)')
    f=one(s,r'(?:mask|filter)(?: is a)? square[^.,;]{0,20}?(\d+)\s*(?:elements?|pixels?)')
    if f and not filt:filt=(f,f)
    radius=one(s,r'(?:半径|radius)(?:为|of|is|=|:| )*(\d+)')
    if radius and not filt:filt=(2*radius+1,)*2
    if not shape or not filt:return
    step=one(s,r'(?:步幅|步长|stride)(?:为|of|is|=|:| )*(\d+)')
    dil=one(s,r'(?:扩张率|空洞率|dilation)(?:为|of|is|=|:| )*(\d+)')
    if (not step and re.search('stride|步长|步幅',s))or (not dil and re.search('dilation|空洞率|扩张率',s)):return
    if re.search(r'(?:步幅|步长|stride|扩张率|dilation)[^。;.]{0,8}\d\s*[x,]\s*\d',s):return
    if len(set(filt))>1 and len(set(shape))>1 and not re.search('宽.*高|高.*宽|width.*height|height.*width',s):return
    a,n,h,reuse=window(shape,filt,(step or 1,)*2,(dil or 1,)*2)
    why=f'内区输出块 {shape}，核 {filt}。输入跨度=(输出数−1)×步幅+(核长−1)×膨胀率+1。连续输入区为 {a[0]}×{a[1]}={n} 个元素，多出 {h} 个。'
    ans=None
    goal=re.split(r'(?:[。;]|[.]\s+)',q.strip('。?. '))[-1]
    if not re.search('per thread|每线程|不同通道|channels|几次|how many times|width|边长|ratio|每行|每列|字节|bytes?|per side|一侧|行数|列数',goal):
        if re.search('input tile|输入块|输入矩形|输入区域',q) and re.search('how many elements|number of elements|多少个?元素|元素总数|共有多少',goal) and not re.search('output elements|输出元素|输出项|多少个?输出',goal):
            ans=n
        if re.search('halo|额外部分|多占多少|额外多少',q) and (step or 1)==1 and (dil or 1)==1 and not re.search('including|包括|包含|包含在内|每边|每侧',q):
            ans=h if re.search('halo (?:elements|cells)|halo.*(?:数量|多占)|额外.*?元素',q) else None
    if not step or step==1:why+=f'每个输出遍历完整核时，运算输入次数与载入区元素数之比为 {reuse}。'
    add('stencil2d',ans,why)

def vectors(s,q,p,add):
    if not re.search(r'conv|卷积',s)or re.search('dilation|stride|步长|空洞|周期|二维|2d|取模',s):return
    def extract(key):
        pat=r'(?<!\w)'+key+r'\s*=\s*[\[{]\s*(-?\d{1,6}(?:\s*[,、]\s*-?\d{1,6}){1,255})\s*[\]}]'
        hits=set(re.findall(pat,s))
        if len(hits)==1:return list(map(int,re.split('[,、]',hits.pop())))
    x=extract('n');k=extract('m')
    if not x or not k or len(k)>len(x)or len(k)%2==0:return
    modes=[t for t,pattern in [('valid',r'\bvalid\b|有效卷积'),('same',r'\bsame\b|同尺寸'),('full',r'\bfull\b|完全卷积')]if re.search(pattern,q)]
    if len(modes)!=1:return
    mode=modes[0];n=len(x);m=len(k);out={'valid':n-m+1,'same':n,'full':n+m-1}[mode]
    why=f'输入 {n} 项，核 {m} 项，{mode} 输出 {out} 项。'
    ans=None
    if re.search('length of (?:the )?output|output length|输出长度|输出元素个数',q):ans=out
    if re.search('不翻转|不反转|without (?:revers|flipp)|cross.correlation|相关运算',s):
        v=stencil1(x,k,mode,False)
    elif re.search('先翻转|先反转|after (?:revers|flipp)|flipped (?:kernel|mask)',s):
        v=stencil1(x,k,mode,True)
    else:v=[]
    if v:
        j=one(q,r'\bp\[(\d+)\]')
        if j is not None and j<len(v) and re.search('从0开始|从 0 开始|zero.based|0.based|下标.*从 0',s):
            why+=f' 对齐相乘累加，输出下标 {j} 的值为 {v[j]}。'
            if not re.search('乘法|addition|multipli|个数|内存|次数|多少次',q):ans=v[j]
        elif len(v)<=24:why+=' 按给定方向逐项相乘累加，得到 '+str(v)+'。'
    add('stencil1d',ans,why)

def tile(s,q,p,add):
    if not re.search(r'gemm|matmul|matrix multipli|矩阵乘|矩阵相乘|矩阵相乘|\.gemm\(',s):return
    def arg(label):return one(s,r'(?<!\w)'+label+r'\s*(?::\s*int\s*)?=\s*(\d+)(?![.\d])')
    m,n,k=[arg(t)for t in ('m','n','k')]
    x,y,z=[arg(t)for t in (r'(?:block_?m|tile_?m|bm|block_size_m)',r'(?:block_?n|tile_?n|bn|block_size_n)',r'(?:block_?k|tile_?k|bk|block_size_k)')]
    if not (x and y and z):return
    why=f'若每块处理 {x}×{y} 输出，K 步长 {z}，每轮单缓冲输入为 ({x}+{y})×{z}={(x+y)*z} 项，未含填充与流水副本。'
    if m and n and k:
        r=gemm(m,n,k,x,y,z)
        why+=f" 按 M×N 输出平铺共 {r['blocks']} 块，K 方向 {r['phases']} 轮，有效乘加 {r['calc']} 次。"
    add('gemm',None,why)

def branch(s,q,p,add):
    if not re.search('warp|束宽|线程束',s)or re.search('loop|循环|嵌套|多个分支|nested|subgroup',s):return
    w=one(s,r'(\d+)\s*(?:线程的?束|个?线程的?warp|threads per warp|路满束)',r'(?:warp size|束宽|宽度|满束宽)(?:为|of|is|:|=| )*(\d+)')
    if not w or w>128:return
    t=one(s,r'(\d+)\s*(?:人|个?线程)(?:执行|走|进入)(?:真|if|长度)')
    costs=re.findall(r'(?:长度|包含|执行|长为|有|真路|假路|路径)(?:为|是|各| |:)*(\d+)\s*(?:条|的路径|指令)',s)
    if not t or t>=w or len(costs)!=2 or not re.search('其余|剩余|余者|others',s):return
    a,b=map(int,costs)
    issued,useful,idle,ratio=simt([(t,w-t)],w,(a,b))
    why=f'若仅计非空路径，串行发射 {a}+{b}={issued} 次，有效槽 {t}×{a}+{w-t}×{b}={useful}，空槽 {idle}，比例 {ratio}。'
    add('simt',None,why)

def bank_layout(bank_count,row_length,lanes):
    positive(bank_count,row_length,lanes)
    if max(bank_count,lanes)>1024:raise ValueError
    period=bank_count//math.gcd(bank_count,row_length)
    depth=ceil(lanes,period)
    padding=next((x for x in range(bank_count)if bank_count//math.gcd(bank_count,row_length+x)>=lanes),None)
    return period,depth,padding

def banks(s,q,p,add):
    if 'bank' not in s or not re.search('同一列|same column|column access|按列访问',s):return
    if re.search('double|float[24]|64位|非连续|广播|跨束|不连续|跳行|双端口|多端口',s):return
    count=one(s,r'(\d+)\s*个?\s*banks?',r'bank\s*(?:数|count)\s*(?:=|为|is)\s*(\d+)')
    width=one(s,r'(?:行宽|物理行距|pitch|row width)\s*(?:为|of|is|=|:)?\s*(\d+)\s*(?:个?\s*float|words|字(?!节))',r'(?:float)\s+\w+\s*\[\d+\]\[(\d+)\]')
    lanes=one(s,r'(\d+)\s*(?:个?线程(?!块)|threads|个?\s*lane[s]?)')
    if not(count and width and lanes)or lanes>count:return
    if not re.search(r'每字|字地址|按字|4\s*(?:b|字节)|32.bit',s):return
    span=re.search(r'第?\s*(\d+)\s*(?:至|到|~)\s*(\d+)\s*行',s)
    if span and int(span[2])-int(span[1])+1!=lanes:return
    if not span and not re.search('连续|consecutive|相邻|每线程一行',s):return
    period,depth,pad=bank_layout(count,width,lanes)
    ans=None
    if re.search('最少|至少|minimum',q)and re.search('补几列|补多少列|padding|填充列|增加几列',q):ans=pad
    elif re.search('冲突度|几路冲突|conflict degree',q)and not re.search('改|padding|填充|消除',q):ans=depth
    why=f'按每字一个bank，步长{width}字，周期={count}/gcd({count},{width})={period}。连续{lanes}行的冲突度{depth}，无冲突最小补列数{pad}。'
    add('bank',ans,why)

def reduction_window(s,q,p,add):
    if not re.search('卷积|相关|点积|correlat|convolution|dot product',s):return
    if re.search('偏置为|池化|步幅|stride|padding|溢出|饱和|跳过|稀疏|normalized|归一化|差值|相差',s):return
    seq=re.findall(r'\[\s*(-?\d+(?:\s*,\s*-?\d+){1,63})\s*\]',s)
    if len(seq)!=2:return
    a,b=[list(map(int,t.split(',')))for t in seq]
    if len(a)!=len(b):return
    dot=sum(x*y for x,y in zip(a,b))
    flip=sum(x*y for x,y in zip(a,reversed(b)))
    rev=bool(re.search(r'(?<!不)(?:先|需)?(?:翻转|反转)(?:核|权重|掩码|卷积核)|flipped kernel|reverse the mask',q))
    fwd=bool(re.search(r'不翻转|不反转|原序|without flipping',q))
    ans=None
    if rev and not fwd and re.search('卷积|convolution',q):ans=flip
    if fwd and not rev and re.search('点积|相关|卷积|dot product',q):ans=dot
    if rev and fwd and '相关'in q and '卷积'in q:
        if re.search(r'求卷积输出[。?]?$|卷积的结果为[。?]?$',q):ans=flip
        elif re.search('求相关输出[。?]?$',q):ans=dot
    if re.search(r'最大|最小|几次|索引|下标|个数|需要|次数|分别|总和|第\d+项',q):ans=None
    add('dot',ans,f'窗口点积，原次序为 {dot}，将权重逆序后为 {flip}。')

def traces(s,q,p,add):
    width=one(s,r'(\d+)\s*槽的束',r'束宽(?:为|是|=)?\s*(\d+)',r'warp size(?: of| is| =)?\s*(\d+)')
    hits=re.search(r'(?:各轮活跃人数|每轮活跃线程数|active lanes per iteration)(?:是|为|=|:)?\s*[\[]?(\d+(?:\s*[,、]\s*\d+){1,64})',s)
    if not width or not hits or not re.search('每轮一条指令|one instruction per iteration',s):return
    vals=list(map(int,re.split('[,、]',hits[1])))
    if not all(0<x<=width for x in vals):return
    total=width*len(vals);use=sum(vals)
    ans=None
    if re.search('未用槽位|空闲槽|无效槽|idle slots',q) and not re.search('率|比例|percent|average|平均|占比',q):ans=total-use
    add('issue',ans,f'发射槽共 {width}×{len(vals)}={total}，活跃槽 {use}，闲置槽 {total-use}。')

def solve(d):
    p=d['p']
    if not p:return None,[]
    q=clean(re.sub('【[^】]*】','',d['stem']))
    s=clean(d['shared']+'\n'+q)
    if len(s)>6200 or re.search(r'\d{10}|未定义|not specified|未知参数|不能确定|无足够信息',s):return None,[]
    records=[]
    def add(name,val,note):records.append((name,val,note))
    for func in (limits,spatial,vectors,tile,branch,banks,reduction_window,traces):
        try:func(s,q,p,add)
        except (ArithmeticError,ValueError,TypeError,IndexError):continue
    notes=[r[-1]for r in records]
    if p['multiple']or p['selectFalse']or re.search('不正确|错误的|不满足|except|incorrect|分别|修改|改变|改为|indicate all|cannot|not true|which of these is false',q):
        return None,notes
    values=[v for v in records if v[1]is not None]
    if len(values)!=1:return None,notes
    name,value,why=values[0]
    vals=[scalar(re.sub(r'\s*(?:threads|elements|个元素|项|个线程|个|blocks)\s*$','',clean(o['text'])))for o in p['options']]
    if not all(vals)or len(set(vals))!=len(vals) or any(u for _,u in vals):return None,notes
    if (value,'') not in vals:return None,notes
    return (p['options'][vals.index((value,''))]['letter'],why,'独立计算 · '+name),notes
