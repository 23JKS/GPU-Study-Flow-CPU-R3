"""Shared CPU routing. No state across questions. Keep user-selected modes unchanged."""
import re
import adaptive,numeric_reader,domain,nb_v4,flow,nanbeige_agent as agent
import measures_r2 as measures,evidence_r2 as ev,resource_model
def extend(d,initial):
    if not d['p']or initial.get('solution') or initial.get('conflict'):return initial
    candidate,extras=measures.solve(d)
    other,info=resource_model.solve(d)
    if candidate and other and candidate[0]!=other[0]:
        return dict(facts=[],conflict=True)
    if candidate or other:return dict(solution=candidate or other)
    extras+=info
    if not extras:return initial
    return dict(initial,facts=list(dict.fromkeys([*extras,*initial.get('facts',[])])),derived=extras)

def category(d):
    if not d['p']:return 'open'
    if d['p']['multiple']:return 'multi'
    stem=d['stem'];text=stem+'\n'+d['shared']
    # A technical name or version number is not itself evidence of arithmetic.
    if numeric_reader.targets(d):return 'scalar'
    expressions=sum(bool(re.match(r'\s*(?:[($+−-]?\d|ceil\(|floor\(|log[2(])',o['text'],re.I)) for o in d['p']['options'])
    numerical=bool(re.search(r'how many|number of|at most|maximum|minimum|length of|how much|多少|最多|至少|所需|大小为|几次|几条|占用率为',stem,re.I))
    if expressions>=2 and (numerical or adaptive.classify(d).task=='choice'):return 'math'
    if numerical and len(re.findall(r'\d+',text))>=2 and not domain.cann(stem):return 'math'
    if re.search(r'__global__|__shared__|(?:threadIdx|blockDim|blockIdx)\.|tl\.|__kernel|#define|__aicore__|T\.Kernel|T\.gemm',text):return 'code'
    return 'concept'

def prefer_lookup(job,d,query,original,automatic,tag):
    purpose=category(d)
    if not automatic or not d.get('_auto_route')or purpose=='open' or getattr(job,'force_nanbeige',False):return None
    job.r2_mode=purpose
    if purpose=='multi':
        items=domain.lookup(job,query,original,automatic=automatic,limit=3)
        job.retrieval_rows=items
        return items
    if tag=='qc'and purpose in ('scalar','math')and not domain.cann(original):
        agent.record(job,'route','数值核算','优先按题面给出的数字和单位计算，避免混入例题常数。')
        return []
    n=2 if purpose in ('scalar','math') else 3
    return ev.lookup(job,d,n)

def constrained(cpu,job,d,ctx):
    job.cpu_grammar=adaptive.grammar(d['p'])
    try:
        if 'Qwen' in cpu.MODEL:
            import qwen_reader as qr
            return qr.direct(job,d,ctx)
        job.cpu_cap=24
        raw,status=cpu.generate(job,nb_v4.request(d,ctx,[]))
        return raw.strip(),raw,status
    finally:job.cpu_grammar=None

