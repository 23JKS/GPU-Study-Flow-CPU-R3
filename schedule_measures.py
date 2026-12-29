"""Static checks for a single array sample, periodic lane predicate, or SM residency trace."""
import re,unicodedata
from collections import Counter
from kernel_tools import require
import formula

def resident(block_warps,begins,ends,capacity):
    require(0<block_warps<=capacity and 0<len(begins)==len(ends)<=1024)
    events=Counter()
    for a,b in zip(begins,ends):
        require(0<=a<b)
        events[a]+=block_warps;events[b]-=block_warps
    now=0;last=min(events);area=0;peak=0
    for t,d in sorted(events.items()):
        area+=(t-last)*now
        last=t;now+=d
        peak=max(peak,now)
    require(now==0 and peak<=capacity)
    return peak,capacity-peak,area

def votes(groups,w,mod,rem,start=0):
    require(0<groups<=65536 and 0<w and 0<=rem<mod)
    def count(n):return (n+mod-1-rem)//mod
    return Counter(count(start+(i+1)*w)-count(start+i*w)for i in range(groups))

def step(n,start,stride,block):
    require(0<=start<n and stride>0 and block>0)
    used=(n-1-start)//stride+1
    blocks=(used+block-1)//block
    return used,blocks,blocks*block-used,start+stride*(used-1)

def measures(s):
    val={};facts=[]
    m=re.search(r'每块(?:固定)?占(?:用)?(\d+)个?warp.*?启动时刻(?:为|=)?\[([0-9,]+)\].*?(?:离开|结束)时刻(?:为|=)?\[([0-9,]+)\].*?(?:最大容量|容量上限)(?:为|=)?(\d+)个?warp',s)
    if m and '左闭右开'in s:
        peak,idle,area=resident(int(m[1]),*[list(map(int,g.split(',')))for g in [m[2],m[3]]],int(m[4]))
        facts.append(f'按事件时刻合并同一时刻的进入和离开，累计占用峰值 {peak} warp，峰值空闲 {idle}，总占用量 {area} warp·时间单位。')
        val={'峰值时(?:仍)?空闲的warp(?:位置)?数':idle,'(?:驻留|同时占用)的?warp(?:数量)?峰值':peak}
    m=re.search(r'连续(\d+)个满(?:束|warp),?(?:束|warp)宽(?:为|=)?(\d+).*?全局编号从(\d+)连续增加.*?全局编号除以(\d+)余(\d+)',s)
    if m and not re.search('剔除|忽略|跳过|仅前|但不|无效|不满|截断|反选',s):
        g,w,start,mod,rem=map(int,m.groups())
        hist=votes(g,w,mod,rem,start)
        hi=max(hist);lo=min(hist);total=sum(k*v for k,v in hist.items())
        facts.append(f'各束按全局编号模 {mod} 余 {rem} 计数。命中人数到束数的分布 {dict(sorted(hist.items()))}，共命中 {total} 人，最大值 {hi} 人出现 {hist[hi]} 束。')
        val={'命中人数最多的束有几个':hist[hi],'命中人数最少的束有几个':hist[lo],'总命中人数':total,'命中人数的最大值':hi}
    m=re.search(r'长度(?:为)?(\d+)的数组只采样零基下标(\d+)、(\d+)、(\d+)等,公差(\d+).*?每个有效输出由一个线程生成.*?每块(\d+)(?:人|个线程),启动最少块',s)
    if m:
        n,first,second,third,stride,b=map(int,m.groups());require(second-first==third-second==stride)
        count,blocks,idle,last=step(n,first,stride,b)
        facts.append(f'零基有效采样点数为 floor(({n}-1-{first})/{stride})+1={count}，末下标 {last}。每块 {b} 人，最少 {blocks} 块，多出 {idle} 人。')
        val={'未产生输出的线程数':idle,'最少(?:启动)?块数':blocks,'有效输出(?:个)?数':count,'最后一次采样的下标':last}
    q=re.split(r'[。!?;\n]',s.strip('。!?;\n'))[-1]
    hits=[v for k,v in val.items()if re.fullmatch(r'(?:求|请问|计算|求出)?'+k+r'(?:为多少|是几|是多少|为)?(?:_{2,})?',q)]
    return hits[0]if len(hits)==1 else None,facts

def solve(d):
    s=re.sub('[ \t\r]','',unicodedata.normalize('NFKC',d['shared']+'\n'+d['stem']).lower())
    if len(s)>3500 or re.search(r'\d{12}|若改|假如改|修改|假设改|不正确|选错|不成立',s):return None,[]
    try:value,facts=measures(s)
    except (ValueError,OverflowError,IndexError):return None,[]
    if value is None:return None,facts
    if d['p']:
        name=formula.match(d['p'],value)
        if not name:return None,facts
    elif '填空'in d['q'][:12] and len(re.findall(r'_{2,}',s))==1:name=str(value)
    else:return None,facts
    return (name,'\n'.join(facts),'离散事件与线程计数'),facts
