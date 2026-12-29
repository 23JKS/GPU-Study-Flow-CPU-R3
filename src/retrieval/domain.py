"""Retrieve independent reference notes. No exam or grading dependencies."""
from pathlib import Path
import json,re,math,unicodedata
from collections import Counter
from functools import lru_cache
DIR=Path(__file__).resolve().parents[2]/'knowledge'
MANUAL=json.loads((DIR/'cann.json').read_text('utf8'))
CARDS=MANUAL['cards']
SCOPE=frozenset(json.loads((DIR/'scope.json').read_text('utf8')))
SPECIAL=frozenset(x['id'] for x in CARDS)
def cann(s):
    return bool(re.search(r'Ascend|昇腾|CANN|NPU|acl(?:rt|nn|Init)|[TL]Que|TPipe|GlobalTensor|LocalTensor|__gm__|__aicore__|EnQue|DeQue|AllocTensor|搬出阶段|搬入阶段|逻辑块',s,re.I))

def tokens(s):
    chunks=re.findall(r'[a-z_][a-z_0-9]{1,50}|[\u4e00-\u9fff]+',s.casefold())
    return {z for x in chunks for z in ([x] if x.isascii() else [x[j:j+2] for j in range(len(x)-1)])} - {
        "选项","正确","多少","错误","下列","以下","的是","一个","单选","多选","给定","什么","填空","大题","程序","每个","哪些","可以","下述","int","for","if","const","float","void","题目"}
CARDTERMS=[(x,tokens(x['title']+' '+x['terms']),tokens(x['body'])) for x in CARDS]
def api_hits(q):
    if not cann(q):return []
    ks=tokens(q)
    scored=[]
    for x,focus,words in CARDTERMS:
        score=4*len(ks&focus)+sum(3 if term.isascii() else 1 for term in ks&words)
        if score:
            scored.append((score,x))
    return [dict(id=x['id'],title="昇腾文档 · "+x['title'],body=x['body']) for n,x in sorted(scored,key=lambda t:-t[0])[:5] if n>=2]

def expand(s):
    bank=[('线程束|warp','warp'),('块内同步|屏障','barrier __syncthreads'),('线程分歧|发散','warp divergence'),
          ('理论占用|驻留','occupancy'),('合并访存|合并访问','coalesced'),('主机.*设备|设备.*主机','cudaMemcpy'),
          ('共享内存|共享存储','shared memory'),('后支配','postdominator'),('原子','atomic'),
          ('合并排序|归并排序','merge sort'),('卷积','convolution'),('矩阵乘','matrix multiplication GEMM'),
          ('直接内存访问','DMA'),('寄存器','registers'),('归约|规约','reduction')]
    return ' '.join(t for p,t in bank if re.search(p,s,re.I))

def doc_text(r):
    return ' '.join(str(r.get(k) or '') for k in ('body','study_note','extra'))
@lru_cache(maxsize=1)
def index():
    import search
    items={};df=Counter()
    for k in sorted(SCOPE):
        r=search.records[k]
        title=tokens(r['title'])
        content=doc_text(r)
        words=tokens(content[:2400])|title
        df.update(words)
        items[k]=(title,words)
    return items,{w:min(6,math.log((len(items)+1)/(n+1))) for w,n in df.items()}

def snippet(r,keys):
    s=re.sub(r'\s+',' ',doc_text(r)).strip()
    if len(s)<=270:return s
    starts=list(range(0,min(2400,len(s)),155))
    return max((s[p:p+270] for p in starts),key=lambda v:len(keys & tokens(v)))

def lookup(job,query,original,automatic=False,limit=3):
    import nanbeige_agent as agent, search, rag
    job.check()
    domain=api_hits(original)
    items=domain[:4]
    if not cann(original):
        q=re.sub(r'【.{1,10}?】',' ',query[:1250])
        q=re.sub(r'\s+',' ',q).strip()
        core=(q+' '+expand(q)).strip()
        ks=tokens(core)
        allitems,weights=index()
        hits=rag.hybrid_find(core,top_k=60,course_only=True)
        candidates={k:i for i,k in enumerate(hits[:80]) if k in SCOPE}
        # Supplement candidates for rare identifiers that dense embeddings miss.
        rare={w for w in ks if weights.get(w,0)>4.6 and w.isascii() and len(w)>=4}
        if rare:
            for k,(title,words) in allitems.items():
                if rare & words:candidates.setdefault(k,90)
        scored=[]
        for k,rank in candidates.items():
            title,words=allitems[k]
            matched=ks&words
            if not matched:continue
            raw=sum(weights[w]*(1.9 if w in title else 1.0) for w in matched)
            raw=raw/(1+len(words)/650)+10/(1+rank/9)
            scored.append((raw,k))
        used=[]
        for gain,k in sorted(scored,reverse=True):
            if gain<4 or (used and gain<max(5,used[0][0]*.42)):continue
            row=search.records[k]
            body=snippet(row,ks)
            if not body:continue
            now=tokens(body)
            if any(len(now&v)>0.70*min(len(v),len(now)) for _,v in used):continue
            items.append(dict(id=k,title=row['title'][:84],body=body))
            used.append((gain,now))
            if len(items)>=limit:break
    label="昇腾接口资料" if cann(original) else "课程混合检索与术语重排"
    agent.record(job,"rag",label,"、".join(x['id'] for x in items) or "缺少匹配证据，保留原题",bool(items))
    if items:job.emit('sources',items=items)
    return items

# The verifier uses operation type, use/def relations and queue ownership.
# It abstains if a slot is ambiguous or if repeated uses disagree.
OPS={
    "Add":r'加法|相加|求和|(?<!\+)\+(?!\+)|加上|加常数|加\s*[-+.\d]',
    "Sub":r'减法|相减|作差|减去|\w\s*-\s*[a-zA-Z]',
    "Mul":r'乘法|相乘|乘以|求积|乘\s*[-+.\d]|乘常|乘标量|缩放|[a-z]\s*\*\s*[a-z]',
    "Div":r'除法|相除|除以',
    "Exp":r'自然指数|指数函数|取指数|指数运算|e 的.*次幂',
    "Ln":r'自然对数',"Abs":r'绝对值',"Sqrt":r'开方|平方根',
    "Duplicate":r'置为|初始化为|填充为|设为|置零|赋为|写入相同'
}
TAG=r'([①-⑳]|_{3,})'
def infer_ops(s):
    s=re.sub(r'\b(?:int|float|double|half|uint32_t)\s*\*','',s)
    return [op for op,pattern in OPS.items() if re.search(pattern,s)]

def api_solution(s):
    if not cann(s) or not re.search(TAG,s):return None
    if re.search('错误的是|错误名称|替代实现',s):return None
    defined={}
    roles={}
    reasons=[]
    operations=infer_ops(s)
    slots=re.findall(TAG,s)
    if any(slots.count(t)>1 for t in set(slots) if t.startswith('_')):return None
    def setslot(t,name,why):
        if t in defined and defined[t]!=name:raise ValueError
        defined[t]=name
        reasons.append(why)
    calls=list(re.finditer(r'(?:AscendC::)?'+TAG+r'(?:<\w+>)?\s*\(([^(){};]+)\)',s))
    try:
        for a in calls:
            mark=a[1]
            if s[:a.start()].rstrip().endswith('.'):continue
            args=[v.strip() for v in a[2].split(',')]
            if not all(re.fullmatch(r'[-+.\w\[\]]+',z) for z in args):continue
            if len(args)==4:
                binary=set(operations)&{'Add','Sub','Mul','Div'}
                if len(binary)!=1:continue
                fn=next(iter(binary))
                scalar=bool(re.fullmatch(r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)[fF]?',args[2]) or re.search("标量|常数",s))
                if scalar:
                    if fn not in ('Add','Mul'):continue
                    fn+='s'
                setslot(mark,fn,"按张量和标量的操作类型区分运算重载")
                roles[args[0]]='write'
                for v in args[1:2 if scalar else 3]:
                    if v in roles:return None
                    roles[v]='read'
            elif len(args)==3:
                unary=set(operations)&{'Exp','Ln','Sqrt','Duplicate','Abs'}
                if len(unary)==1:
                    fn=next(iter(unary))
                    setslot(mark,fn,"单输入函数或常量初始化")
                    roles[args[0]]='write'
                    if fn!='Duplicate': roles[args[1]]='read'
        owner={}
        for a in re.finditer(r'(\w+)\s*=\s*(\w+)\s*\.\s*'+TAG+r'(?:<\w+>)?\s*\(\s*\)',s):
            var,q,mark=a.groups()
            owner[var]=q
            r=roles.get(var)
            if not r and len(set(slots))==1:
                if re.search("领取|消费|出队|取出|取走|出列",s):r='read'
                elif re.search("申请|分配",s):r='write'
            if r:setslot(mark,{'read':'DeQue','write':'AllocTensor'}[r],q+"提供"+("已有" if r=='read' else "待写")+"局部张量")
        for a in re.finditer(r'(\w+)\s*\.\s*'+TAG+r'\s*\(\s*(\w+)\s*\)',s):
            q,mark,var=a.groups()
            if var in owner and q!=owner[var]:return None
            r=roles.get(var)
            if not r and len(set(slots))==1:
                if re.search(r'回收|释放|归还',s):r='read'
                elif re.search(r'入队|发布|交给|提交|送入|交由',s):r='write'
            if r:setslot(mark,{'read':'FreeTensor','write':'EnQue'}[r],q+"完成局部张量生命周期操作")
        if len(slots)==1 and not defined:
            mark=slots[0]
            candidate=None
            if 'GlobalTensor' in s and '__gm__' in s and re.search('绑定|关联|设置地址',s):candidate='SetGlobalBuffer'
            elif re.search(r'AscendCL|aclrt',s,re.I) and re.search(r'选用|选择设备|设置设备|指定设备|切换设备',s):candidate='aclrtSetDevice'
            elif re.search(r'逻辑块|核号|块号|核索引|blockDim',s) and re.search(TAG+r'\s*\(\s*\)',s):
                if re.search(r'(?:核|块).{0,4}(?:总数|总量|个数|数量)',s):candidate='GetBlockNum'
                elif re.search(r'编号|块号|核号|索引|第\s*\d+\s*号|当前块|起始',s):candidate='GetBlockIdx'
            elif 'aclnn' in s and '工作区' in s and re.search('执行器|查询|空间',s):
                known=set(operations)&{'Add','Mul','Sub','Div','Exp','Abs','Sqrt'}
                if len(known)==1:
                    candidate='aclnn'+next(iter(known))
                    if not re.search('执行阶段|第二段|已.*查询|已.*获得',s):candidate=None
            if candidate:setslot(mark,candidate,"依据调用对象类型、作用域和操作阶段")
    except ValueError:return None
    if set(slots)!=set(defined):return None
    return "、".join(defined[k] for k in sorted(defined)), "，".join(dict.fromkeys(reasons))
