"""Question-only CPU routing. No answer references, dataset IDs or model outputs."""
import re, unicodedata
from dataclasses import dataclass
import domain, nanbeige

@dataclass(frozen=True)
class Plan:
    mode:str
    think:int
    final:int
    task:str

def classify(d, fast=False):
    p=d['p']
    fill=bool(re.search(r'【填空】|填空题',d['q'][:20]))
    direct=Plan('直接作答',0,28 if p else 64 if fill else 640,'direct')
    if fast:return direct
    stem=unicodedata.normalize('NFKC',d['stem']+'\n'+d['shared'])
    stem=re.sub(r'【[^】]*】',' ',stem)
    numerals=re.findall(r'\d+(?:\.\d+)?',stem)
    code=bool(re.search(r'__global__|__shared__|<<<|[;{}]|threadIdx|blockIdx|__syncthreads|#include',stem))
    math_goal=re.search(r'求出|多少|几[个条次路组束拍]|计算结果|求值|最[大小少多]|占用率|复用率|利用率|比例|加速比|平均|几倍|有效带宽|吞吐率|周期数|运算量|字节数|下标|偏移|冲突度|命中率|掩码|发射数|线程数|合并后|上限',stem)
    symbol=bool(re.search(r'函数名|方法名|缩写|填写.{0,6}(?:名称|接口|术语|关键字)|[_.]_{2,}(?:<[^<>]*>)?\s*\(|::_{2,}|宏名|补全.{0,6}名',stem))
    if not p and fill and symbol:return direct
    if p:
        alternatives=sum(bool(re.match(r'\s*[($（+-−]?\s*(\d|[.]\d)',o['text'])) for o in p['options'])
        needs=alternatives>=2 or bool(math_goal and len(numerals)>=2 and (code or not p['multiple']))
        if not needs:return direct
        task='choice'
    elif fill:
        if not (len(numerals)>=2 or (math_goal and numerals)) or (domain.cann(stem) and not math_goal):
            return direct
        task='fill'
    else:
        # Source shown for analysis is distinct from a request to write a program.
        program=bool(re.search(r'编写|写出|写.{0,15}(?:核函数|核代码|代码|程序|函数体|启动语句|主机函数|CUDA\s*核)|补全.{0,12}(?:程序|代码)|实现.{0,15}(?:核函数|kernel)|用.{0,8}(?:CUDA|共享内存).{0,8}实现|给出.{0,10}(?:代码|程序|函数体)',stem,re.I))
        if program and not symbol:return Plan('编程推导',512,960,'code')
        if ('【大题】' in d['q'] or '【编程】' in d['q'] or
            (math_goal and len(numerals)>=2)):
            return Plan('综合推导',416,768,'open')
        return direct
    complex_=code or len(numerals)>=6 or len(stem)>160 or (p and p['multiple'])
    return Plan('多步计算' if complex_ else '数值计算',320 if complex_ else 192,
                24 if task=='choice' else 56,task)

def instruction(plan,d,facts,hints,context,notes):
    if plan.task=='choice':
        goal='核对题设、单位和选项，完成计算。最终答案只输出选项的大写字母。'
        if d['p']['multiple']:goal+='逐项判断，所有正确字母按顺序连写。'
    elif plan.task=='fill':
        goal='按题设单位仔细计算并核对，最终只写填空内容一行。不要重复等号、题干或解释。'
    elif plan.task=='code':
        goal='按指定接口、线程布局和数据类型编写代码。核对边界、同步与生命周期。先给出题目要求的精简可用代码，回答其余小问。不要重复题干、添加无关的main或头文件。'
    else:
        goal='按题设逐项计算并检查边界、单位。最终逐问列简短算式和结果，逐一回答，不复述题干。无需代码时不要另附程序。若是编号填空，只按顺序输出接口名。'
    pieces=[goal]
    if facts or hints: pieces+=['本机计算与约束，须核对适用条件',*facts,*hints]
    # For arithmetic keep unrelated example numbers out of the problem.
    if context and (notes or plan.task in ('code','open') or domain.cann(d['stem'])):
        pieces+=['参考资料，以题设为准',context if notes else context[:640]]
    if d['shared']:pieces+=['公共材料',d['shared']]
    return [dict(role='user',content=nanbeige.clean('\n'.join(pieces+['题目',d['q']])))]

def grammar(p):
    if not p:return None
    labels=''.join(o['letter'] for o in p['options'])
    if not re.fullmatch('[A-H]{2,8}',labels):return None
    if not p['multiple']:return 'root ::= ['+labels+']'
    options=[]
    for i,c in enumerate(labels):
        parts=['"'+c+'"']+['"'+v+'"? ' for v in labels[i+1:]]
        options.append(' '.join(parts))
    return 'root ::= '+' | '.join(options)
