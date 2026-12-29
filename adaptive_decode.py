"""Budgeted two-stage offline decoding. Only final answers and numeric timings are kept."""
import time,json,re
from adaptive import grammar

def count(engine,text):
    with engine.post('/tokenize',dict(content=text,add_special=False,parse_special=True)) as r:
        if r.status!=200:raise ValueError("本地分词失败。")
        return len(json.load(r)['tokens'])

def progress(job,reason,used,budget):
    job.emit('model_progress',tokens=used,planning=False,thinking=reason,budget=budget)

def run(engine,job,prompt,cap,stop,reason=False,rule=None):
    payload=dict(prompt=prompt,n_predict=cap,temperature=0,seed=7301,stream=True,cache_prompt=True,stop=stop)
    if rule:payload['grammar']=rule
    chunks=[];event={}
    progress(job,reason,0,cap)
    with engine.post('/completion',payload) as r:
        if r.status!=200:
            raise RuntimeError('本机生成服务未接受请求，请核对提示长度和运行库。')
        for line in r:
            job.check()
            if not line.startswith(b'data: '):continue
            if line[6:].strip()==b'[DONE]':break
            event=json.loads(line[6:])
            if 'error' in event:raise ValueError('本机生成服务报错，请核对输入长度。')
            chunks.append(event.get('content',''))
            if len(chunks)%16==0:progress(job,reason,len(chunks),cap)
    if event.get('truncated'):raise ValueError('题面被截断，请缩短输入。')
    times=event.get('timings') or {}
    n=event.get('tokens_predicted',times.get('predicted_n',len(chunks)))
    reason_stop='limit' if event.get('stop_type')=='limit' or event.get('stopped_limit') else event.get('stop_type','done')
    return ''.join(chunks),dict(tokens=n,stop=reason_stop,timings=times,cache=times.get('cache_n',0))

def generate(engine,job,messages,plan,p):
    job.check()
    engine.boot(job)
    job.used_local_model=True
    begin=time.monotonic()
    prefix=engine.prompt_text(messages).rsplit('<think>',1)[0]+'<think>\n'
    n=count(engine,prefix)
    room=engine.CONTEXT-n-32
    if room<72:raise ValueError('本题超过本地上下文容量，请缩短题面或公共材料。')
    cap=min(plan.final,max(64,room-40))
    budget=min(plan.think,room-cap)
    if budget<32:raise ValueError('上下文不足以完成计算，请缩短材料。')
    job.emit('notice',text=f'{plan.mode}，最多推导 {budget} 个 token，回答另留 {cap} 个 token。')
    try:
        scratch,stage=run(engine,job,prefix,budget,['</think>','<|im_end|>','<|im_start|>'],True)
        # Preserve the KV prefix across the transition. Enforce a final channel
        # even if generation didn't stop naturally within its reasoning budget.
        lead=getattr(job,'answer_prefix','')
        prompt=prefix+scratch.rstrip()+'\n</think>\n\n'+lead
        total=count(engine,prompt)
        cap=min(cap,engine.CONTEXT-total-4)
        if cap<8:raise ValueError('没有足够的剩余空间生成最终答案。')
        stops=['<|im_end|>','<|im_start|>','<think>']
        if plan.task=='fill':stops+=['\n\n']
        answer,meta=run(engine,job,prompt,cap,stops,rule=grammar(p))
        answer=answer.split('</think>')[-1].strip()
        fallback=not bool(answer)
        if lead and answer and not answer.startswith(lead) and not (lead.startswith(chr(96)) and answer.startswith(chr(96)*3)):
            answer=lead+answer
        if fallback:
            answer,meta=run(engine,job,prefix+'\n</think>\n\n',cap,stops,rule=grammar(p))
            answer=answer.split('</think>')[-1].strip()
    except BaseException:
        engine.close()
        raise
    status='limit' if meta['stop']=='limit' else ('done' if answer else 'review')
    if not getattr(job,'cpu_calls',None):job.cpu_calls=[]
    job.cpu_calls.append(dict(role='answer',text=answer,status=status,policy=plan.mode,input_tokens=n,
        reason_limit=budget,reason_tokens=stage['tokens'],reason_stop=stage['stop'],
        answer_prompt_tokens=total,answer_cache_tokens=meta['cache'],output_limit=cap,
        generated=meta['tokens'],timings=meta['timings'],reason_timings=stage['timings'],
        elapsed=round(time.monotonic()-begin,3),empty_retry=fallback))
    return answer,status
