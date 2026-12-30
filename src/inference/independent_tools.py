"""Read the stem, let the local model issue one typed call, then check its output."""
import re
import operands
import json
import unicodedata
from dataclasses import dataclass
import callable_tools
import cfg_tools
import graph_measures
import measurement
import nanbeige_agent as events
import program_check
import r3_review
import tool_planner

@dataclass
class Observation:
    name: str = ''
    proof: str = ''
    metric: object = None
    grounded: bool = False

def body(d):
    stem = re.sub(r'^\s*【(?:单选|多选|不定项|填空|计算题|选择题)】','',d['stem']).strip()
    return (d['shared']+'\n'+stem).strip()

def graph_data(text):
    raw=unicodedata.normalize('NFKC',text)
    raw=re.sub(r'[ \t\r'+chr(96)+']|【[^】]+】','',raw).replace('->','→')
    if '→' not in raw:return None
    try:
        return graph_measures.read(raw)
    except (ValueError,IndexError,KeyError):
        return None

OPS=['严格支配点数','严格后支配点数','直接支配点','直接后支配点','支配点数含自身','后支配点数含自身',
     '入度','出度','回边数','有向边总数','节点总数','其他方法']
def graph_call(cpu,job,text,graph):
    a,z,edges,pred,succ=graph
    names=sorted(pred)
    # Restrict the argument vocabulary to nodes explicitly named in the query.
    # A query with no node name may refer to the entry/exit via a pronoun.
    tail=re.split(r'[。；;!?！？\n]',text.strip().rstrip('。；;!?！？'))[-1]
    mentioned=[k for k in names if re.search(r'(?<![A-Za-z0-9_])'+re.escape(k)+r'(?![A-Za-z0-9_])',tail)]
    names=mentioned or names
    menu='\n'.join(chr(65+i)+'. '+name for i,name in enumerate(OPS))
    msg=[dict(role='system',content='根据问题选择一项图算法和它的目标节点。严格支配不含节点本身。直接支配点是距离最近的严格支配点。没有适用的方法时选其他方法。'),
         dict(role='user',content=text+'\n'+menu+'\n待求：'+tail+'。选择方法及查询节点。')]
    node=' | '.join(json.dumps(k) for k in names)
    g='root ::= [A-H] " " node | [I-L]\nnode ::= '+node
    action,status=r3_review.run(cpu,job,msg,g,32,role='tool_plan')
    if not action or status!='done':raise ValueError('图操作不完整')
    letter,_,n=action.partition(' ')
    i=ord(letter)-65
    if i<8 and n not in names:raise ValueError('节点不存在')
    if i==11:return Observation()
    desc=OPS[i]+' '+n
    events.record(job,'tool_plan','模型选择图算法',desc)
    if i<6:
        t=cfg_tools.dominators(succ,z) if i%2 else cfg_tools.dominators(pred,a)
        strict=t[n]-{n}
        why=n+' 的严格'+('后' if i%2 else '')+'支配集合为 {'+', '.join(sorted(strict))+'}。'
        if i in (2,3):
            value=cfg_tools.immediate(t,n)
            return Observation('cfg',why+desc+' 的结果为 '+str(value)+'。')
        value=len(strict)+(i>=4)
    elif i in (6,7):
        items=sorted((pred if i==6 else succ)[n]);value=len(items)
        why='相邻节点为 {'+', '.join(items)+'}。'
    elif i==8:
        t=cfg_tools.dominators(pred,a)
        items=[u+'→'+v for u,v in edges if v in t[u]]
        value=len(items);why='终点支配起点的边为 {'+', '.join(items)+'}。'
    else:
        value=len(edges)if i==9 else len(pred)
        why='按完整有向边表统计。'
    why+=desc+' 的结果为 '+str(value)+'。'
    return Observation('cfg',why,measurement.Result('cfg',value,'',why),len(mentioned)==1 or i>=8)

def quantitative(d):
    # Eligible if the options present quantities. The planner never sees these texts.
    p=d.get('p')
    if not p or p['multiple']or p['selectFalse']:return False
    for option in p['options']:
        text=measurement.norm(option['text'])
        if not re.match(r'^[+−(\[\-]?\d',text):return False
        if len(text)>64:return False
    return True

def structured(text):
    return bool(graph_data(text)or tool_planner.dimensions(text)or
                tool_planner.grid_args(text)or tool_planner.vectors(text))

def bound(call,text):
    # Restrict automatic changes to values explicitly recoverable from a typed input.
    # The calculation button can still use every registered operation.
    import ast
    def literals():
        return [ast.literal_eval(arg)for arg in ast.parse(call,mode='eval').body.args]
    if call.startswith('grid('):
        return tool_planner.grid_args(text)==tuple(literals())
    selected=call.partition('(')[0]
    typed=operands.tagged(text)
    tags=operands.FIELDS.get(selected,())
    support=sum(bool(operands.field_value(typed,selected,i))for i in range(len(tags)))
    if support>=2:
        return True
    if call.startswith('launch('):
        shape=tool_planner.dimensions(text)
        args=literals()
        return bool(shape and list(shape)==args[:2] and len(args)==3 and args[-1]==1)
    if call.startswith('pool('):
        vals=tool_planner.vectors(text)
        args=literals()
        return (len(vals)==1 and args[1]==vals[0]and len(args)==3
                and str(args[0]) in re.findall(r'(?<!\d)\d+(?!\d)',re.sub(r'\[[^\]]+\]', '', text)))
    if selected in ('calc','percent','bytes','degrees','count','sumover','simd','divergent'):
        # A free formula must reproduce at least two distinct source literals. Reject
        # novel literals other than ordinary unit factors and zero-based indexing.
        src=set(re.findall(r'(?<![0-9])[0-9]+',text))
        used=set(re.findall(r'(?<![0-9])[0-9]+',call))
        return len(src&used)>=2 and not (used-src-{'0','1','2','4','8','16','32','64','100','1024'})
    return support>0

def get(cpu,job,d):
    text=body(d)
    if re.search(r'(?mi)^[ \t]*[A-H][.、．)]\s+',text):
        events.record(job,'abstain','独立求值已跳过','题干或公共材料可能还含选项，请确认题面格式。',False)
        return Observation()
    try:
        graph=graph_data(text)
        if graph:
            obs=graph_call(cpu,job,text,graph)
        else:
            call,status=tool_planner.plan(cpu,job,text)
            if status!='done':raise ValueError('调用未写完整，跳过本次计算')
            if call=='skip()':return Observation()
            if call=='cuda()':
                obs=Observation('cuda',program_check.check(text,cancel=job.check))
            else:
                metric=callable_tools.run(call)
                converted=measurement.byte_conversion(metric,d['stem'])
                proof=metric.proof+('\n单位换算：'+converted+'。' if converted else '')
                obs=Observation(metric.tool,proof,metric,bound(call,text))
    except (ValueError,ArithmeticError,IndexError,TypeError,KeyError,SyntaxError,RecursionError)as exc:
        msg=str(exc)[:120] if isinstance(exc,ValueError)else '参数范围、括号或数据类型不合要求。'
        events.record(job,'tool_error','独立求值未通过检查',msg,False)
        return Observation()
    if obs.proof:
        events.record(job,'tool_result','本地独立求值',obs.proof)
        job.emit('calculation',proof=obs.proof,value=obs.metric.display()if obs.metric else '检查结果')
    return obs

def links(obs,d):
    if obs.metric is None:return ''
    return measurement.correspondences(obs.metric,d)
