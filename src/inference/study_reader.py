"""Offline reading strategies. Input is a parsed question, optional course evidence and unit-checked facts."""
import re
import route_r2 as r2
import flow,domain,adaptive,numeric_reader as nr,qwen_reader as qr,nanbeige_agent as agent

def probe(job):
    job.cpu_calls[-1]['role']='value_probe'

def extract(raw,d):
    pick=qr.letters(raw,d)
    if pick:return pick
    # Allow an explicit final label followed by the selected option's value.
    m=re.search(r'(?:^|\n)(?:\s|\*)*(?:最终答案|答案|正确选项|应选)[为是:：\s*]*([A-H](?:[，、, ]*[A-H])*)[。.*:：）) \t]*(?:\d.*)?$',raw.strip())
    return qr.letters(m[1],d) if m else ''

def choose(job,d,ctx,hint,policy):
    p=d['p']
    vals=nr.targets(d) if not domain.cann(d['stem']) else None
    numeric=bool(vals) or getattr(job,'r2_mode',None) in ('scalar','math') or (not getattr(job,'r2_mode',None) and adaptive.classify(d).task=='choice')
    single_pass=getattr(job,'single_choice_pass',False)
    if vals and policy['expression'] and not single_pass:
        value,expr=qr.predict_expr(job,d)
        pick=nr.bind(vals,value)
        if pick:
            proof=expr+' = '+value+vals[1]
            agent.record(job,'binding','数值与选项核对','本机算式求值，结果与唯一选项匹配。列式由模型提出，仍需核对题意。')
            return flow.outcome(pick,proof,'Qwen · 算式求值')
        probe(job)
    review=policy['multi_check'] if p['multiple'] else numeric and policy['math_check']
    if review:
        if p['multiple']:
            instr='逐项独立核对题干限定，尤其是范围、必要条件、同步点和反例。每项限十个字说明判据，不要重述题目。'
            instr+=('不定项可选一项或多项。' if '不定项' in d['q'] else '这是多选题。')
            instr+='最后另起一行写“最终答案”及全部应选大写字母，按升序连写，不加标点。'
            raw,status=qr.infer(job,instr,qr.question(d),ctx,384,hint)
        else:
            instr='先算出题目所求的量，写简短算式并对照选项，不复述题目。最多用五行。最后另起一行写“最终答案”及一个选项字母，不附数值。'
            raw,status=qr.infer(job,instr,qr.question(d),'',416 if single_pass else 288,hint)
        letter=extract(raw,d)
        if letter and status=='done':
            return flow.outcome(letter,raw,'Qwen · 逐项判断' if p['multiple'] else 'Qwen · 计算核对')
        if single_pass:
            return flow.outcome('',raw,'Qwen · 首答未完成',status=status if status!='done' else 'review')
        probe(job)
        agent.record(job,'fallback','重新提取选项','未能识别完整选项，按原题和草稿重新核算。',False)
        ctx=(hint+'\n以下为未核对的草稿，可能有误，请独立核算。\n'+raw[:600])[:820]
    elif hint:
        ctx=(hint+'\n'+ctx)[:900]
    pick,raw,status=qr.direct(job,d,ctx)
    if not pick:pick=extract(raw,d)
    if not single_pass and (not pick or status!='done'):
        probe(job)
        pick,raw,status=r2.constrained(qr.cpu,job,d,ctx[:750])
    return flow.outcome(pick,raw,'Qwen · 选项直答',status=status if pick else 'review')

def complete(job,d,ctx,hint):
    mode=adaptive.classify(d).task
    q=qr.question(d)
    if '填空' in d['q'][:12]:
        if mode=='fill':
            instr='列式并核对数值，最多三行。最后另起一行写“最终答案”后紧跟所填内容，不加题面已给的单位或标点。'
            raw,status=qr.infer(job,instr,q,'',272,hint)
            m=re.search(r'(?:^|\n)[\s*]*(?:最终答案|答案)[为是：:*\s]*([^\n]{1,85})\s*$',raw)
            if m and status=='done':
                return flow.outcome('',m[1].strip(' ：:。*'+chr(96)),'Qwen · 计算填空')
            probe(job)
            ctx=(hint+'\n未核对的草稿\n'+raw[:550]).strip()
        raw,status=qr.infer(job,'只写空格处要填的内容，保留原有大小写，不重复题干、单位和解释。',q,ctx,60)
        return flow.outcome('',raw.strip(' 。*'+chr(96)),'Qwen · 填空',status=status if raw else 'review')
    if mode=='code':
        instr=('按题设语言写精简、语法正确的可用代码，给出全部要求的小问。没有要求的主函数、头文件、输入输出示例都省略。'
             'CUDA 使用标准 CUDA C++，核对地址单位、线程映射、边界和同步范围。共享变量被其他线程读取前须同步，屏障要让全块共同到达。'
             '若题目只要求填空，则只逐个列出所填内容。')
        cap=1100
    else:
        instr='逐问列出必要公式、关键代入和结论。按题目要求给精确值和单位，明确区分容量、带宽与传输量。要解释的问题给出依据。不要复述题目，简短作答。若仅要求填写接口名，按顺序逐个给出。'
        cap=960
    raw,status=qr.infer(job,instr,q,ctx,cap,hint)
    return flow.outcome('',raw,'Qwen · '+('编程' if mode=='code' else '综合作答'),status=status if raw else 'review')
