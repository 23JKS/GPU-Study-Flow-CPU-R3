"""Conservative API hole typing by namespace, arity and operand origin.
An undecided call is returned to the reader. No source snippets are executed."""
import re
import domain
from collections import defaultdict
BLANK=r'([①-⑳]|_{3,})'
MARK=re.compile(BLANK)
def solve(text):
    slots=MARK.findall(text)
    if not slots or not domain.cann(text) or re.search(r'例外|错误的|不能使用|不合法|不可用',text):return
    if re.search('aclnn',text,re.I):
        # The two-stage single-op driver is a host API, even with four arguments.
        if len(slots)!=1 or not re.search('执行器|工作区|workspace|Executor',text,re.I):return
        explicit=set(re.findall(r'\baclnn([A-Z]\w*?)GetWorkspaceSize\b',text))
        ops=explicit or set(domain.infer_ops(text))&{'Add','Mul','Sub','Div','Exp','Abs','Sqrt'}
        if len(ops)!=1:return
        name='aclnn'+next(iter(ops))
        m=re.search(BLANK+r'\s*\(([^();]{1,200})\)',text)
        if not m:return
        args=[a.strip() for a in m[2].split(',')]
        if len(args)==4 and re.search(r'执行阶段|第二段|已.*查询|已.*获得|已.*就绪|发起计算|实际执行',text):
            return name,"主机侧单算子调用，执行器和工作区已就绪，匹配四参数执行阶段。"
        if re.search(r'获取.*大小|查询.*大小|第一段',text) and '&' in args[-1] and len(args)>4:
            return name+'GetWorkspaceSize',"根据工作区容量与执行器的输出地址识别查询阶段。"
        return
    if re.search(r'AscendCL|aclrt|ACL_MEMCPY',text,re.I):
        trial=driver(text,slots)
        if trial:return trial
        if len(slots)==1:return domain.api_solution(text)
        return
    # Existing typed checker already covers standard queue lifetimes.
    base=domain.api_solution(text)
    if base:return base
    if len(set(slots))<2 or not re.search(r'AscendC|Ascend C|TQue|LocalTensor',text,re.I):return
    # Replace only known, unambiguous data-copy holes with their API and infer
    # allocation / publication / release from producer-consumer data flow.
    return vector(text,slots)

def finish(slots,bindings,note):
    if set(slots)!=set(bindings) or any(len(v)!=1 for v in bindings.values()):return
    return '、'.join(next(iter(bindings[x])) for x in sorted(bindings)),note

def driver(s,slots):
    if any(x.startswith('_')for x in slots)and len(slots)>1:return
    names=defaultdict(set)
    calls=list(re.finditer(BLANK+r'\s*\(\s*(&?)\s*(\w+)\s*\)',s))
    streams=set(re.findall(r'aclrtStream\s+(\w+)',s))
    streams.update(m[3]for m in calls if m[2] and re.search('流|stream',s,re.I))
    for var in streams:
        grabs=[m for m in calls if m[3]==var]
        create=[m for m in grabs if m[2]]
        # Only a matched creation, synchronization and teardown can resolve
        # otherwise identical one-argument stream calls by program order.
        if len(create)==1 and '创建' in s:names[create[0][1]].add('aclrtCreateStream')
        other=[m for m in grabs if not m[2]]
        if len(other)==2 and re.search(r'等待|同步.*流',s)and re.search(r'销毁|释放.*流',s) and re.search('依次|顺序|先.*再',s):
            if re.search(r'(?:等待|同步)[^。]{0,100}(?:销毁|释放)',s):
                names[other[0][1]].add('aclrtSynchronizeStream')
                names[other[1][1]].add('aclrtDestroyStream')
        if len(other)==1:
            if re.search('销毁',s) and not re.search('等待|同步流',s):names[other[0][1]].add('aclrtDestroyStream')
            if re.search('等待|同步流',s) and not re.search('销毁',s):names[other[0][1]].add('aclrtSynchronizeStream')
    # Determine memory residence from explicit declarations. Do not guess
    # directions from the order of the two transfers.
    loc=defaultdict(set)
    ident=r'[A-Za-z_][A-Za-z_0-9]*'
    for m in re.finditer(rf'({ident}(?:\s*(?:、|与|和|,|，)\s*{ident})*)\s*(?:均|都)?(?:为|是|指向|在)(?:已分配的|预分配的)?(主机|设备)',s):
        for v in re.findall(ident,m[1]):loc[v].add(m[2])
    for m in re.finditer(r'aclrtMemcpy(?:Async)?\s*\(([^;()]+)\)',s):
        args=[v.strip()for v in m[1].split(',')]
        if len(args)not in (5,6) or not MARK.fullmatch(args[4]):continue
        dst,src=loc[args[0]],loc[args[2]]
        if len(dst)!=1 or len(src)!=1:continue
        conv={'设备':'DEVICE','主机':'HOST'}
        names[args[4]].add('ACL_MEMCPY_'+conv[next(iter(src))]+'_TO_'+conv[next(iter(dst))])
    return finish(slots,names,'按流句柄的取址与生命周期、复制参数中源地址和目标地址的所属空间分别核对。')

def vector(s,slots):
    if any(k.startswith('_') for k in slots):return
    assigned={};actions=defaultdict(set);access=defaultdict(set)
    ops=set(domain.infer_ops(s))
    calls=list(re.finditer(r'(?:(\w+)\s*=\s*)?(?:(\w+)\s*\.\s*)?'+BLANK+r'(?:<[^<>]+>)?\s*\(([^;()]*)\)',s))
    if set(m[3]for m in calls)!=set(slots):return
    for m in calls:
        v,q,k,raw=m.groups()
        if q and v and not raw.strip():assigned[v]=(q,k)
    for m in calls:
        v,q,k,raw=m.groups()
        if q:continue
        args=[a.strip()for a in raw.split(',')]
        if len(args)not in (3,4):return
        dst,src=args[:2]
        if len(args)==3 and (re.search(r'\[.+\]',src) or re.search(r'\[.+\]',dst)) and (dst in assigned or src in assigned):
            actions[k].add('DataCopy')
        elif len(args)==4:
            tags=ops&{'Add','Mul','Sub','Div'}
            if len(tags)!=1:return
            op=next(iter(tags))
            if re.fullmatch(r'[-+]?[\d.]+[fF]?',args[2]) or re.search(r'(?:标量|常数)',s):
                if op not in ('Mul','Add'):return
                op+='s'
            actions[k].add(op)
        else:
            tags=ops&{'Exp','Ln','Abs','Sqrt','Duplicate'}
            if len(tags)!=1:return
            actions[k].update(tags)
        if dst in assigned:access[dst].add('producer')
        for var in args[1:-1]:
            if var in assigned:access[var].add('consumer')
    for m in calls:
        v,q,k,raw=m.groups()
        if not q:continue
        var=v if not raw.strip() else raw.strip()
        if var not in assigned or assigned[var][0]!=q or len(access[var])!=1:return
        producer=access[var]=={'producer'}
        if v and not raw.strip():actions[k].add('AllocTensor' if producer else 'DeQue')
        elif not v and raw.strip():actions[k].add('EnQue' if producer else 'FreeTensor')
        else:return
    return finish(slots,actions,'依据搬运方向、形参与局部张量生产消费关系完成，所有重复编号须一致。')
