"""Finite GPU resource, coverage and tiled-traffic calculations. All parameters must come from the prompt."""
from dataclasses import dataclass
from fractions import Fraction
from math import prod
import re
from measures_r2 import clean,ceil,one,positive,window
from numeric_reader import scalar

@dataclass(frozen=True)
class SM:
    threads:int
    blocks:int
    width:int
    warp_slots:int|None=None
    registers:int|None=None
    shared:int|None=None
    def capacity(self,t,rpt=0,bytes_per_block=0):
        positive(self.threads,self.blocks,self.width,t)
        if self.threads<self.width or self.blocks>128 or t>min(1024,self.threads):raise ValueError()
        w=ceil(t,self.width)
        caps=[self.blocks,self.threads//t,(self.warp_slots or self.threads//self.width)//w]
        if rpt:
            if not self.registers:raise ValueError()
            caps.append(self.registers//(rpt*t))
        if bytes_per_block:
            if not self.shared:raise ValueError()
            caps.append(self.shared//bytes_per_block)
        b=min(caps)
        return b,b*t,w*b

def area(s):
    """Parse a shape only if its two axes are unambiguous."""
    pair=re.fullmatch(r'\(?\s*(\d+)\s*(?:x|\*|,)\s*(\d+)\s*\)?',s)
    if pair:return int(pair[1])*int(pair[2])
    return None

def candidate(s):
    t=clean(s).strip(' .。')
    match=re.fullmatch(r'(\d+)\s*(?:thread )?blocks?\s*(?:with|of|,|x|\*)\s*(\d+)\s*(?:threads?(?: (?:each|per block))?)?',t)
    if match:return int(match[2]),int(match[1])
    t=re.sub(r'^(?:a |one )?(?:thread )?block(?:s)?(?: size)?(?: of|:| is|=| with)?\s*','',t)
    t=re.sub(r'\s*(?:threads?(?:/block| per block| each)?|个?线程)(?:\s*\(.*?\))?$','',t)
    t=t.strip(' .')
    value=area(t)or (int(t)if t.isdecimal()else None)
    return value,None

def choices(s,q,p,found):
    if not re.search(r'\bsm[s]?\b|multiprocessor|每个?sm',s):return
    if not re.search(r'occupancy|驻留|占用率|resident|active (?:threads|warps)',q):return
    if not re.search('highest|largest|maximum|maximi|greatest|best|最多|最大|最高',q):return
    if re.search('register|shared memory|寄存器|共享|granular|allocation unit|smem|multi.kernel|different kernels|cooperative|per grid|等于多少',s):return
    cap=one(s,r'(\d+)\s*threads?\s*(?:/|per |on (?:an? )?)sm\b',r'(?:up to|limit of|at most|maximum of|hold|accommodate|support|handle|allow)\s*(\d+)\s*(?:active |resident )?threads?\b',r'(?:最多|最大)(?:可)?(?:支持|容纳|驻留)\s*(\d+)\s*个?线程(?!块)')
    lim=one(s,r'(\d+)\s*(?:thread )?blocks?\s*(?:/|per |on (?:an? )?)sm\b',r'(?:up to|at most|maximum of|and|,|hold|accommodate|support|allow)\s*(\d+)\s*(?:resident |active )?(?:thread )?blocks?\b',r'(?:最多|上限为)\s*(\d+)\s*个?(?:线程)?块')
    warp=one(s,r'(\d+)\s*threads?\s*(?:/|per )warp',r'warp (?:size|width)\s*(?:is|of|=|:)?\s*(\d+)')or 32
    if not(cap and lim)or lim>=cap or not 1<=warp<=128 or cap%warp:return
    device=SM(cap,lim,warp)
    configs=[candidate(o['text'])for o in p['options']]
    if not all(t and t<=min(cap,1024)for t,b in configs):return
    if any(b is None for t,b in configs) and any(b is not None for t,b in configs):return
    ratings=[]
    for t,limit in configs:
        b,_,_=device.capacity(t)
        if limit is not None:b=min(b,limit)
        ratings.append((b*t,b*ceil(t,warp)))
    note=f'只按给出的线程数和块数限制，每 SM 最多 {lim} 块、{cap} 个线程。'+' '.join(f'块长 {t} 可驻留 {prod0} 线程、{nw} 束。'for (t,_),(prod0,nw)in zip(configs,ratings))
    best=[i for i,(n,w)in enumerate(ratings)if n==max(x[0]for x in ratings) and w==max(x[1]for x in ratings)]
    if len(best)==1 and all(b is None for t,b in configs) and len({x[0] for x in configs})==len(configs)and all(t%warp==0 for t,_ in configs):
        found.append(('SM 资源枚举',best[0],note))
    else:found.append(('SM 资源枚举',None,note))

def numeric_index(p,x):
    nums=[scalar(o['text'].strip().rstrip('。.'))for o in p['options']]
    if len(nums)<3 or not all(nums) or len(set(nums))!=len(nums) or any(u for _,u in nums):return None
    return nums.index((x,''))if x is not None and (x,'')in nums else None
def convolution(s,q,p,found):
    if not re.search('convolution|卷积',s):return
    if re.search(r'\b3.?d\b|多通道|channels|stride|pooling|池化|dilat|步幅|步长|空洞|separable|转置卷积|boundary tile|corner tile|边界块|边缘块|最后一块',s):return
    o=one(s,r'output tile.{0,38}?square.{0,22}?(\d+)\s*(?:elements?|pixels?|points?)',r'(?:output tile width|output_tile_width|tile_width|output_tile_size|输出块边长)\s*(?:is|of|=|为|:)?\s*(\d+)')
    f=one(s,r'(?:mask|filter)(?: width|_width| size|_size| is| of|=|:| a| square| with| units| )*\s*(\d+)(?:\s*(?:elements?|pixels?|points?|on each side|entries|x\1\b)|(?=[.,; ]))',r'(?:mask|filter|kernel).{0,30}?square.{0,20}?(\d+)\s*(?:elements?|pixels?|points?)',r'\b(\d+)\s*x\s*\1\s*(?:mask|filter|convolution kernel)')
    if not(o and f) or not re.search('square|2.?d|二维|方形',s)or max(o,f)>32768:return
    if re.search(r'\d+\s*x\s*\d+',s)and any(a!=b for a,b in re.findall(r'(\d+)\s*x\s*(\d+)',s)):return
    size,n,halo,reuse=window((o,o),(f,f));side=size[0]
    msg=f'内区单通道卷积，输出边长 {o}，核边长 {f}，单位步长。输入边长 {o}+{f}−1={side}，输入 {n} 项，halo 多 {halo} 项。每块完整遍历核有 {o*o*f*f} 次乘加，输入平均复用 {reuse} 次。'
    goal=re.split(r'[.;。]',q.rstrip('.?。'))[-1]
    ans=None
    if not re.search('bytes?|per thread|outer|inner|minimum number of threads|percentage|ratio|except|less than|at least|at most|每个线程|字节',goal):
        if re.search('halo (?:cells|elements)|number of halo|halo.*总数',goal)and not re.search('including|include|excluding|width|each side|per side|per row',goal):ans=halo
        elif re.search('input tile|input (?:data )?elements|输入块',goal):
            if re.search('width|on each side|edge length|边长',goal):ans=side
            elif re.search('how many (?:input )?(?:elements|pixels|points)|number of (?:input )?(?:elements|pixels)|共有多少个?元素',goal)and not re.search('excluding|not count|times|reuse|excluding halo|without halo',goal):ans=n
    found.append(('卷积输入范围',numeric_index(p,ans),msg))

def aligned_warps(bx,by,nx,ny,warp):
    """One thread per output. Count empty, mixed and full warps in rectangular edge blocks."""
    positive(bx,by,nx,ny,warp)
    if bx*by>1024 or warp>128:raise ValueError
    ax,tailx=divmod(nx,bx);ay,taily=divmod(ny,by)
    full=empty=mixed=0
    for x,cx in [(bx,ax),(tailx,int(tailx>0))]:
        for y,cy in [(by,ay),(taily,int(taily>0))]:
            if not(cx and cy):continue
            for start in range(0,bx*by,warp):
                end=min(bx*by,start+warp)
                n=sum(t%bx<x and t//bx<y for t in range(start,end))
                if n==0:empty+=cx*cy
                elif n==end-start:full+=cx*cy
                else:mixed+=cx*cy
    return full,mixed,empty

def launch(s,q,p,found):
    if not re.search('warp|线程束|越界|invalid threads|idle threads',q):return
    if re.search('coarsen|stride|grid.stride|每线程多个|每线程两|two elements|multiple elements|unroll|stencil|halo|__shfl|convolution|卷积|reduction|归约',s):return
    w=one(s,r'warp (?:size|width)\s*(?:of|=|is|:)?\s*(\d+)',r'(\d+) threads per warp',r'束宽(?:为)?(\d+)')or 32
    if not re.search('boundary|bounds check|边界|越界|向上取整|ceil|last block|尾块',s):return
    nx=one(s,r'(?:vector length|array length|vector size|vector of length|vector of size|数组长度|向量长度)\s*(?:is|=|of|:|为)?\s*(\d+)',r'(\d+)\s*(?:element|元素的)\s*vector')
    bx=one(s,r'(\d+) threads (?:per|in each) block',r'block size\s*(?:is|of|=|:)?\s*(\d+)\s*threads',r'每块(?:有|包含)?\s*(\d+)\s*个?线程')
    if not(nx and bx and 1<=w<=128)or bx>1024:return
    if not re.search(r'one (?:output |input )?element|每个?线程.{0,8}(?:一个|1个)元素|thread.*single element',s):return
    blocks=ceil(nx,bx)
    full,mixed,empty=aligned_warps(bx,1,nx,1,w)
    ans=None
    msg=f'一线程负责一项，需 {blocks} 块，末块有效 {nx-(blocks-1)*bx} 人，总空余 {blocks*bx-nx} 人。按每束 {w} 人，边界判断全有效、部分有效、全无效束数依次是 {full}、{mixed}、{empty}。'
    if re.search('how many warps|多少个?线程束',q)and 'last block'not in q and not re.search('non.diverg|not diverge|不发生',q):
        if re.search('diverg|发散|分歧',q):ans=mixed
        elif re.search('entirely inactive|fully inactive|完全无效',q):ans=empty
        elif re.search('total|launched|总共',q):ans=full+mixed+empty
    found.append(('边界掩码',numeric_index(p,ans),msg))

def scalar_arg(s,q,key):
    name=rf'(?<![a-z0-9_])(?:{key})(?![a-z0-9_])'
    pattern=name+r'\s*(?:=|is|of|:|为|is set to|is set as)\s*(\d+)(?!\w)'
    return one(q,pattern)or one(s,pattern)
def program(s,q,p,found):
    if not re.search(r'\btriton\b|tl\.|tilelang|t\.kernel|program_id',s):return
    warps=scalar_arg(s,q,'num_warps|number of warps per (?:program|block)')
    w=one(s,r'(\d+)\s*threads\s*(?:/|per )warp',r'warp size\s*(?:is|=|of)?\s*(\d+)')
    if not w and re.search(r'nvidia|\bcuda\b',s):w=32
    b=scalar_arg(s,q,'block_size|block size|elements per program')
    if not(warps and w and 0<warps<=64 and w<=128):return
    msg=f'每个 program 使用 {warps} 束，束宽 {w}，共 {warps*w} 线程。'
    if b and b>0:
        msg+=f' 若均匀分摊一维满块 {b} 个元素，平均每线程 {Fraction(b,warps*w)} 项。'
    wp=one(s,r'(\d+)\s*warps\s*(?:/|per )sm')
    bp=one(s,r'(\d+)\s*(?:thread )?blocks\s*(?:/|per )sm')
    rp=one(s,r'(\d+)\s*(?:个)?(?:32.bit|32 位)?\s*(?:寄存器|registers)\s*(?:/|per )sm')
    reg=scalar_arg(s,q,'maxnreg|registers per thread')
    if wp and bp:
        n=min(wp//warps,bp)
        msg+=f' 仅看块数和束数，每 SM 最多 {n} 个 program。'
        if rp and reg:msg+=f' 若每线程实际需 {reg} 个寄存器，忽略分配粒度，上限降为 {min(n,rp//(reg*warps*w))}。'
    found.append(('程序启动布局',None,msg))

def solve(d):
    p=d.get('p')
    if not p or p['multiple'] or p['selectFalse']:return None,[]
    q=clean(re.sub('【[^】]*】','',d['stem']))
    s=clean(d['shared']+'\n'+q)
    if len(s)>6200 or re.search(r'\d{10}|不正确|错误选项|not true|incorrect|except|not possible',s):return None,[]
    hits=[]
    for fn in (choices,convolution,launch,program):
        try:fn(s,q,p,hits)
        except (ValueError,ArithmeticError,TypeError,IndexError):continue
    ans=[x for x in hits if x[1]is not None]
    if len(ans)==1:
        k,i,why=ans[0]
        return (p['options'][i]['letter'],why,'资源与分块 · '+k),[x[2]for x in hits]
    return None,[x[2]for x in hits]
