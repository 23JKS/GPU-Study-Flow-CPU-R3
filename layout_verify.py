"""Small reusable layout calculators for long, numeric GPU questions."""
import re
from math import ceil
from formula import traffic,norm,fmt,one
from fractions import Fraction
def layout(blocks,n,w):
    if not 0<min(blocks,n,w) or max(blocks,n,w)>10**10:raise ValueError
    per=(n+w-1)//w
    return (blocks*n,per,blocks*per,(n-1)%w+1,Fraction(n,w*per))

def coalesced(lo,hi,base,step,item,width):
    if not (0<=lo<=hi<1024 and 0<=base and step>0 and 0<item<=16 and 0<width<=4096):raise ValueError
    addresses=[base+i*step for i in range(lo,hi+1)]
    start,end,n,b,frac=traffic(addresses,item,width)
    return addresses[0],addresses[-1],start,end,n,b,len(addresses)*item,frac

def facts(text):
    s=norm(text).replace('×','*')
    if len(s)>4000 or re.search(r'\d{11}|基址偏移|不对齐|未对齐|错位|非连续|字节偏移|不连续|假设错误',s):return []
    out=[]
    warp=one(s,r'warp(?:宽度?|大小)[为=是:]*(\d+)',r'束宽[为=是:]*(\d+)')
    blocks=one(s,r'(\d+)个(?:线程)?块[,。]')
    threads=one(s,r'每块(\d+)个?线程')
    if warp and blocks and threads and not re.search('每线程处理|分支|发散|空闲|屏蔽|掩码|不同大小|有效线程|二维|三维',s):
        variants=[threads]+[int(x) for x in re.findall('每块改(?:为|成)([0-9]+)个?线程',s)]
        for k in variants[:3]:
            a,p,q,m,f=layout(blocks,k,warp)
            out.append(f'每块{k}线程时，总计{a}线程，含尾束每块ceil({k}/{warp})={p}束，共{q}束。末束活跃{m}人，每束分配{warp}槽，总利用率{a}/({q}×{warp})={fmt(100*f)}%。')
    if '扇区'not in s or '对齐'not in s or 'float'not in s or re.search('float[234]|double|half|不计|字节间隔|8字节|64位',s):return out
    w=one(s,r'(\d+)(?:b|字节)(?:的)?扇区',r'扇区(?:大小)?(?:为|=)?(\d+)(?:b|字节)')
    align=one(s,r'(\d+)(?:b|字节)对齐')
    active=re.search(r'lane(\d+)(?:至|到|~|-)(\d+)(?:活跃|有效)',s)
    count=one(s,r'连续的?(\d+)个线程',r'(\d+)个连续线程')
    if active:a,b=int(active[1]),int(active[2])
    elif count and re.search('(?:编号|线程号|lane|下标)(?:从|自)0|从0开始的线程号|线程号为0|零基线程号',s):a,b=0,count-1
    else:return out
    arrays=re.findall(r'[a-z]\[(?:(\d+)\+)?(?:(\d+)\*)?(?:[tli]|lane)(?:\+(\d+))?\]',s)
    if not(w and align and align%w==0)or len(arrays)!=1:return out
    left,step,right=arrays[0]
    if left and right:return out
    stride=int(step or 1);offset=int(left or right or 0)
    versions=[(offset,stride)]
    if not re.search('改为|改成|变为|替换',s):
        pass
    elif m:=re.search(r'(?:把|将)(\d+)(?:改为|改成|替换为)(\d+)',s):
        old,new=int(m[1]),int(m[2])
        if old==offset and old!=stride and (left or right):versions.append((new,stride))
        elif old==stride and old!=offset and new>0 and step:versions.append((offset,new))
    for base,st in versions:
        first,last,sa,sb,n,amount,valid,eff=coalesced(a,b,base,st,4,w)
        out.append(f'下标{base}+{st}×线程号，首末元素{first}、{last}。按字节地址整除{w}，首末扇区{sa}、{sb}，去重共{n}个，实际传输{n}×{w}={amount} B，有效载荷{valid} B，利用率{fmt(100*eff)}%。')
    return out
