"""Read-only passage selection for the offline course corpus."""
from functools import lru_cache
from collections import Counter,defaultdict
import math,re,unicodedata
import domain,search,rag,nanbeige_agent as agent

STOP=set("""is was as the how which following what when would should can be by may below many on an these for from of in if to other with or all could has have only such these will here where without it given each this its that some any true false correct wrong about such following result does do does not into total also are then there we our assume program code answer select statements statement refers about you using choose all above used use must relevant best need possible always one two and so when most below options int unsigned float long void return double const bool true false include size_t uint32_t example apply device gpu cuda""".split())
IGNORE=set("中文 题意 选择 假设 根据 要求 如下 计算 表示 可用 完成 关于 函数 代码 结果 语句 正确 错误 输出 输入 问题 下列 下述 依次 分析 语义 程序 举例 哪个 下面 如何 这里 常用 是否 已知 这些 需要 说法 说法 哪些 作用 操作 条件 进行 常见 场景 可以 线程".split())
ALIASES=(
 ('occupancy','占用率','驻留率','驻留线程','resident warps'),
 ('shared memory','共享内存','共享存储','__shared__'),
 ('bank conflict','存储体冲突','银行冲突','bank冲突'),
 ('coalesced','合并访问','合并访存','coalescing'),
 ('global memory','全局内存','全局存储器'),
 ('constant memory','常量内存','常数存储器'),
 ('local memory','局部内存','本地存储器'),
 ('warp divergence','分支发散','线程分歧','branch divergence'),
 ('thread block','线程块','blockdim'),('warp','线程束','线程组'),
 ('grid stride','网格步进','grid-stride'),('barrier','屏障','__syncthreads'),
 ('data transfer','数据传输','数据拷贝','memory copy'),
 ('pinned','锁页','page-locked','页锁定'),
 ('register spilling','寄存器溢出','寄存器溢写'),('unified memory','统一内存','managed memory'),
 ('atomic','原子操作','原子加','atomicadd'),('reduction','规约','归约'),
 ('prefix sum','前缀和','scan'),('matrix multiplication','矩阵乘','gemm','matmul'),
 ('convolution','卷积','halo'),('arithmetic intensity','算术强度','计算强度'),
 ('throughput','吞吐量'),('latency','延迟'),('bandwidth','带宽'),
 ('synchronization','同步','synchronisation'),('asynchronous','异步'),
 ('cache','高速缓存'),('dynamic parallelism','动态并行'),
 ('triton','tl.arange','tl.load','tl.store'),('ascend c','昇腾','ascendc'),
 ('opencl','work-group','work-item','工作项','工作组'),('openacc','#pragma acc'),
 ('mpi','消息传递'),('tiling','分块','tile size'),('postdominator','后支配'),
 ('register','寄存器'),('stream','流并发','cuda stream'),('tensor core','张量核心'),
)
IDENT=re.compile(r'\b(?:cuda\w+|__\w+__|cublas\w+|cuFFT\w+|mpi_\w+|cl[A-Z]\w+|atomic\w+|(?:tl|T)\.\w+|(?:acl|aclrt)\w+|(?:threadIdx|blockIdx|blockDim|gridDim)\.[xyz])\b')
def canon(s):
    return re.sub(r'\s+',' ',unicodedata.normalize('NFKC',s).casefold()).strip()
def words(s):
    return (domain.tokens(s)-STOP-IGNORE)|{x.lower()for x in IDENT.findall(s)}
def gloss(s):
    q=canon(s)
    out=[]
    for group in ALIASES:
        if any((t in q if not t.isascii() else re.search(r'(?<![a-z])'+re.escape(t)+r'(?![a-z])',q))for t in group):
            out.extend(t for t in group[:2] if t not in q)
    if re.search('原子加|atomic add',q):out.append('atomicAdd')
    if re.search('计算强度|算术强度|arithmetic intensity',q):out.append('roofline FLOP byte')
    return ' '.join(dict.fromkeys(out))[:158]
def query_parts(d):
    stem=re.sub(r'【[^】]+】','',d['stem'])
    options=[x['text']for x in d['p']['options']] if d['p'] else []
    # Shared listings can be many pages. Restrict their contribution to actual symbols.
    ids=lambda s:list(dict.fromkeys(IDENT.findall(s)))
    side=ids(d['shared'])
    terms=words(stem)
    if len(terms)<4 or not ids(stem):
        extra=Counter(v for x in options for v in set(ids(x)))
        side+=sorted(extra,key=lambda k:(-extra[k],k))[:7]
    if len(terms)<3:
        shared=Counter(t for x in options for t in words(x) if t.isascii() and len(t)>3)
        side+=sorted(k for k,n in shared.items()if n>=2)[:5]
    side=' '.join(dict.fromkeys(side))[:180]
    return stem,side,gloss(stem+' '+side)
@lru_cache(maxsize=1)
def index():
    # Existing course material only. The query and answers never enter this table.
    inv=defaultdict(list);doc={}
    for k in sorted(domain.SCOPE):
        r=search.records[k];title=words(r['title'])
        body=re.sub(r'\s+',' ',domain.doc_text(r)).strip()[:2800]
        w=words(body)|title
        doc[k]=(title,w,body)
        for token in w:inv[token].append(k)
    weight={t:min(7.0,math.log(1+(len(doc)-len(ids)+.5)/(len(ids)+.5))) for t,ids in inv.items()}
    return inv,doc,weight

def segment(body,weights,cap):
    if len(body)<=cap:return body
    starts={0,max(0,len(body)-cap)}
    for token in sorted(weights,key=weights.get,reverse=True)[:14]:
        pos=body.casefold().find(token)
        if pos<0:continue
        p=max(0,pos-65)
        for mark in ['。','. ','；','? ']:
            j=body.rfind(mark,p,min(pos,p+64))
            if j!=-1:p=j+len(mark);break
        starts.add(p)
    def score(p):
        w=words(body[p:p+cap])
        return (sum(weights[t]for t in weights if t in w),-p)
    i=max(starts,key=score)
    return body[i:i+cap].strip()

def retrieve(job,d,limit=3):
    stem,side,extra=query_parts(d)
    # Keep specialized API matches ahead of broad keyword matches.
    if domain.cann(stem)or domain.cann(side):
        cards=domain.api_hits(stem+' '+side)
        if cards:
            query=words(stem+' '+side)-{'ascend','cann','ascendc','昇腾','接口'}
            original={c['id']:c for c in domain.CARDS}
            def affinity(c):
                focus=original[c['id']]
                labels=words(focus['terms']+' '+focus['title'])
                return sum(3 if w.isascii() else 1 for w in query&words(c['body']))+4*len(query&labels)
            return sorted(cards,key=affinity,reverse=True)[:min(4,limit+1)]
    job.check()
    inv,doc,idf=index()
    symbols={s.lower()for s in IDENT.findall(stem)}
    core=words(stem);supp=words(side)-core
    expansion=words(extra)-core-supp
    weights={}
    for group,factor in [(core,1.),(supp,.54),(expansion,.58)]:
        for k in sorted(group):
            if k in idf and idf[k]>=1.05:weights[k]=idf[k]*factor*(1.85 if k in symbols else 1.)
    if not weights:return []
    keys=sorted(weights,key=lambda t:(-weights[t],t))[:32]
    vector_query=' '.join([stem[:460],side,extra]).strip()
    pool={k:i for i,k in enumerate(rag.hybrid_find(vector_query,top_k=55,course_only=True)[:75])if k in doc}
    for token in keys[:8]:
        if len(inv[token])<=85:
            for k in inv[token]:pool.setdefault(k,98)
    ranked=[]
    for k,rank in pool.items():
        title,w,body=doc[k]
        if not body or len(body)<18:continue
        found=[t for t in keys if t in w]
        if not found:continue
        evidence=set(found)
        if not(evidence & (core|supp))and len(evidence & expansion)<2:continue
        score=sum(weights[t]*(1.55 if t in title else 1.) for t in found)
        score=score/(1+len(w)/520)+9/(1+rank/12)
        if not any(len(t)>=4 and t.isascii() for t in found)and len(found)<2:score*=.5
        if symbols and not (symbols&w):score*=.67
        if re.search(r'contents|目录|index of',body[:65],re.I)or body.count('...')>6:score*=.44
        ranked.append((score,k))
    out=[];seen=[];coverage=set();best=0.
    for score,k in sorted(ranked,key=lambda a:(-a[0],a[1]))[:24]:
        if score<max(5.4,.48*best):break
        title,w,body=doc[k]
        text=segment(body,weights,275 if not out else 205)
        tw=words(text)
        found=tw&set(keys)
        if not found or any(len(tw&s)>.57*min(len(s),len(tw))for s in seen):continue
        if out and found<=coverage and (len(out)>1 or score<best*.77):continue
        if not out:best=score
        seen.append(tw);coverage|=found
        out.append(dict(id=k,title=search.records[k]['title'][:75],body=text))
        if len(out)>=limit:break
    return out

def lookup(job,d,limit=3):
    items=retrieve(job,d,limit)
    agent.record(job,'rag','本地双语检索与片段筛选','、'.join(x['id']for x in items)or'匹配不足，未附资料',bool(items))
    if items:job.emit('sources',items=items)
    job.retrieval_rows=items
    return items
