"""Optional second reading of a parsed question. No persistent state or answer keys."""
import re
import adaptive, nb_v4, numeric_reader, flow, measurement

def run(cpu,job,messages,grammar,cap,prefix='',role='verification'):
    changed={'cpu_grammar':grammar,'cpu_cap':cap,'answer_prefix':prefix}
    saved={k:vars(job)[k]for k in changed if k in vars(job)}
    try:
        vars(job).update(changed)
        answer,status=cpu.generate(job,messages)
        job.cpu_calls[-1]['role']=role
        return answer.strip(),status
    finally:
        for k in changed:vars(job).pop(k,None)
        vars(job).update(saved)

def independent(cpu,job,d):
    msg=nb_v4.request(d,'',[])
    raw,status=run(cpu,job,msg,adaptive.grammar(d['p']),24,role='answer')
    return raw if status=='done' else ''

def reason_first(cpu,job,d,ctx='',evidence='',role='verification'):
    rule=adaptive.grammar(d['p'])
    if not rule:return '', ''
    # A brief, public solution, followed by a machine-readable selection.
    what=('多选，逐项核对条件，选全所有应选项。'if d['p']['multiple']else'单选，核实所求量和单位。')
    if d['p']['selectFalse']:what+='注意要找错误或不符合条件的一项。'
    if evidence:what+='独立试算可能列式有误，核对其前提和所求量。'
    context='\n'.join(z for z in (ctx[:640],evidence)if z)
    msg=[dict(role='system',content='你是 GPU 架构与编程助教。以题设为准。先用一两句话写关键依据，计算时列出必要算式。然后另起一行写“答案：”和选项字母，多个字母按升序连写。'),
         dict(role='user',content=(('参考资料\n'+context+'\n')if context else '')+d['shared']+'\n'+d['q']+'\n'+what)]
    g=r'root ::= [^\n\r ] [^\n\r]{1,145} "\n答案：" pick'+'\n'+rule.replace('root ::=','pick ::=')
    raw,status=run(cpu,job,msg,g,315,'解析：',role=role)
    proof,_,pick=raw.partition('\n答案：')
    return pick if status=='done'else '',proof.removeprefix('解析：').strip()

def checked_option(cpu,job,d,proof):
    """Ask the reader to bind an independently calculated result to an actual option."""
    rule=adaptive.grammar(d['p'])
    msg=[dict(role='system', content='你是 GPU 课程助教。按题设核对计算记录的前提、单位和所求量。若记录适用，选择与最终结果一致的选项。只给选项字母。'),
         dict(role='user',content=d['shared']+'\n'+d['q']+'\n待核对的计算记录\n'+proof[:850])]
    raw,status=run(cpu,job,msg,rule,24,role='verification')
    if status!='done' or not raw or len(set(raw))!=len(raw):return ''
    letters={o['letter']for o in d['p']['options']}
    if not set(raw)<=letters or (len(raw)>1 and not d['p']['multiple']):return ''
    return raw

def corroborate(cpu,job,d,obs):
    import independent_tools as tools
    import nanbeige_agent as log
    hints=tools.links(obs,d)
    matches=set(re.findall(r'与 ([A-H]) 的数值等价',hints))
    if len(matches)!=1:return ''
    log.record(job,'units','单位与数值核对',hints)
    exact=measurement.byte_choice(obs.metric,d)
    if exact:
        # The model checks the interpretation and operands. Exact unit conversion
        # and option lookup are deterministic and cannot be changed by re-decoding.
        msg=[dict(role='system',content='请核对计算方法、所求量和代入参数。核算记录已完成精确单位换算和选项匹配。若方法与题意一致，输出“通过”。若条件不符或信息不足，输出“存疑”。'),
             dict(role='user',content=d['shared']+'\n'+d['q']+'\n核算记录\n'+obs.proof+'\n'+hints)]
        verdict,status=run(cpu,job,msg,'root ::= "通过" | "存疑"',12)
        ok=status=='done' and verdict=='通过'
        log.record(job,'verification','模型核对用量和单位','已确认计算条件和选项。' if ok else '模型未确认计算条件，请核对参数。',ok)
        return exact if ok else ''
    chosen=checked_option(cpu,job,d,obs.proof+'\n'+hints)
    if chosen not in matches:
        log.record(job,'abstain','求值和模型判断不一致','保留首次判断，建议复核参数和目标量。',False)
        return ''
    return chosen

def review(job,d,answer):
    """Keep the original decision unless supported by an independent check."""
    import cpu_engine as cpu
    import nanbeige_agent as log
    import independent_tools as tools
    p=d['p']
    if not p or answer['status']!='done' or not answer['pick']:return answer
    original=answer['pick']
    if not job.used_local_model:
        # Have the active model check a tool-only initial answer.
        chosen=checked_option(cpu,job,d,answer['proof'])
        if chosen==original:
            log.record(job,'verification','模型核对通过','模型阅读题面并核对了本地验算记录。')
            return answer
        if chosen:
            log.record(job,'verification','模型和验算结果不一致','模型选择 '+chosen+'，本地记录对应 '+original+'，请核对。',False)
            return flow.outcome(chosen,chosen,'模型复核 · 与验算不一致')
        return dict(answer,status='review')
    if p['multiple'] or p['selectFalse']:return answer
    if not (tools.quantitative(d)or numeric_reader.targets(d)):
        return answer
    obs=tools.get(cpu,job,d)
    if obs.grounded:
        checked=corroborate(cpu,job,d,obs)
        if checked:
            log.record(job,'verification','模型核对独立结果','原判断 '+original+'，模型复核 '+checked+'。')
            return flow.outcome(checked,obs.proof,'模型复核 · '+obs.name)
    return answer


def calculate(job,d,simulate=False):
    """User-selected calculation. No answer options enter the first model request."""
    import cpu_engine as cpu
    import nanbeige_agent as log
    import independent_tools as tools
    import program_check
    job.phase(3,'单独读取题干与公共材料')
    job.checkpoint(3,'独立求值时不提供选项。',stem=d['stem'],shared=d['shared'])
    job.phase(4,'选择并执行本地工具')
    if simulate:
        src=tools.body(d)
        obs=tools.Observation('cuda',program_check.check(src,cancel=job.check))
        log.record(job,'program_check','按指定的 CUDA 用例检查',obs.proof)
    else:
        obs=tools.get(cpu,job,d)
    job.checkpoint(4,obs.proof or '未取得可靠的工具结果，交由模型独立作答。')
    job.phase(5,'核对初算结果和单位')
    job.checkpoint(5,obs.proof or '模型将核对题设。',stem=d['stem'],shared=d['shared'])
    job.phase(6,'模型提交答案与解析')
    if d['p']:
        pick=corroborate(cpu,job,d,obs)
        if pick:
            return flow.outcome(pick,obs.proof,'计算题 · 模型核对 '+obs.name)
        candidate=measurement.byte_choice(obs.metric,d)
        if candidate:
            msg=obs.proof+f'\n按换算结果对应选项 {candidate}，模型未确认计算条件，请复核。'
            return flow.outcome('',msg,'计算题 · 用量待核对',status='review')
        pick,proof=reason_first(cpu,job,d,'',obs.proof)
        if not pick:
            pick=independent(cpu,job,d)
            proof=pick
        return flow.outcome(pick,proof or '未取得结论，请核对。','计算题 · 模型作答',status='done'if pick else 'review')
    messages=[dict(role='system',content='你是 GPU 课程助教。核对题意和检查记录，用中文简要给出结论和依据。不得声称在真实 GPU 上运行过。'),
              dict(role='user',content=tools.body(d)+'\n本地计算记录\n'+obs.proof[:900])]
    text,status=run(cpu,job,messages,None,420,role='answer')
    if obs.proof:text+='\n\n独立核算\n'+obs.proof
    return flow.outcome('',text,'程序检查'if simulate else'计算题 · 模型作答',status=status if text else 'review')
