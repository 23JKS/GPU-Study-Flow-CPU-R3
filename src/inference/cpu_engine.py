"""CPU-only llama.cpp completion backend for the offline Study Flow UI."""
from pathlib import Path
from functools import partial
import os,sys,time,json,re,socket,subprocess,http.client,atexit,secrets
import app,flow,local_runtime as rt,nanbeige,nb_v4,nanbeige_agent as agent
import formula,domain,llama_host,choice_output
BASE=Path(__file__).resolve().parents[2]
EXE=BASE/'models/runtime/llama-server.exe'
CONTEXT=4096
PROFILES={
    'v4':('Nanbeige4.2-3B · V4', 'router_v4', '你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模型。'),
    'qwen':('Qwen3.5-9B','router_qwen','你是 GPU 架构与并行编程的助教。遵守题设条件。')
}
MANIFEST={k:json.loads((BASE/'deploy/manifests'/(k+'-parts.json')).read_text('utf8')) for k in PROFILES}
# This installation may have V4, V7, Qwen, or any combination of them.
v7_index=BASE/'deploy/manifests/v7-parts.json'
if v7_index.is_file():
    PROFILES['v7']=('Nanbeige4.2-3B · V7', 'router_v4', PROFILES['v4'][2])
    MANIFEST['v7']=json.loads(v7_index.read_text('utf8'))
STATE=BASE/'.state'/'model.txt'
ACTIVE=None
WEIGHTS=None
SYSTEM=''
MODEL=''
PROC=None
PORT=None
TOKEN=secrets.token_urlsafe(18)
def available(key):
    if key not in PROFILES:return False
    m=MANIFEST[key]
    f=BASE/'models'/m['name']
    return EXE.is_file() and f.is_file() and f.stat().st_size==m['size']

def installed():
    return available(ACTIVE)

def options():
    return [{'id':k,'name':v[0],'installed':available(k)}for k,v in PROFILES.items()]

def preferred():
    try:key=STATE.read_text('ascii').strip()
    except (OSError,UnicodeError):key=''
    if available(key):return key
    return next((k for k in PROFILES if available(k)),None)

def loaded():return PROC is not None and PROC.poll() is None
def close():
    global PROC
    if loaded():
        PROC.terminate()
        try:PROC.wait(10)
        except subprocess.TimeoutExpired:PROC.kill();PROC.wait()
    PROC=None
atexit.register(close)
def post(route,data=None,timeout=400):
    c=http.client.HTTPConnection('127.0.0.1',PORT,timeout=timeout)
    try:
        c.request('POST' if data is not None else 'GET',route,json.dumps(data).encode() if data is not None else None,
                  {'Authorization':'Bearer '+TOKEN,'Content-Type':'application/json'})
        return c.getresponse()
    except BaseException:
        c.close()
        raise
def boot(job):
    global PROC,PORT
    if loaded():return
    if not installed():raise RuntimeError('本地模型缺失，请完整解压 CPU 离线包。')
    job.emit('notice',text='正在加载本机 CPU 量化模型。')
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        PORT=s.getsockname()[1]
    t,tb=llama_host.cpu_threads(limit=6)
    cwd,mp=llama_host.model_location(EXE,WEIGHTS)
    args=[str(EXE),'--host','127.0.0.1','--port',str(PORT),'--api-key',TOKEN,'--no-webui','--offline',
          '-m',mp,'-c',str(CONTEXT),'-b','512','-ub','256','-ngl','0','-np','1','-t',str(t),'-tb',str(tb),
          '--cache-ram','0','--no-warmup','--log-disable']
    PROC=subprocess.Popen(args,cwd=cwd,stdin=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    deadline=time.monotonic()+180
    while time.monotonic()<deadline:
        if not loaded():raise RuntimeError('CPU 模型服务无法启动，检查内存与安装包完整性。')
        job.check()
        try:
            with post('/health',timeout=2) as r:
                if r.status==200:return
        except OSError:pass
        time.sleep(.25)
    close()
    raise RuntimeError('等待本机 CPU 服务超时。')
def prompt_text(m):
    if not any(r['role']=='system' for r in m):m=[dict(role='system',content=SYSTEM)]+m
    return ''.join('<|im_start|>'+v['role']+'\n'+nanbeige.clean(v['content'])+'<|im_end|>\n' for v in m)+'<|im_start|>assistant\n<think>\n\n</think>\n\n'
def generate(job,messages,tools=()):
    if tools:raise ValueError('CPU 版仅采用可从题面直接取参的本地工具。')
    job.check();boot(job)
    prefix=getattr(job,'answer_prefix','')
    prompt=prompt_text(messages)+prefix
    cap=getattr(job,'cpu_cap',512)
    job.used_local_model=True
    start=time.monotonic();parts=[];last={}
    streaming=getattr(job,'stream_answer',False)
    stops=['<|im_end|>','<|im_start|>']
    if streaming:stops+=['<think>','</think>']
    try:
        with post('/completion',dict(prompt=prompt,n_predict=cap,temperature=0,stream=True,cache_prompt=True,
            seed=7301,stop=stops,
            **({'grammar':job.cpu_grammar} if getattr(job,'cpu_grammar',None) else {}))) as response:
            if response.status!=200:
                raise ValueError('CPU 生成失败，请检查输入长度。')
            for line in response:
                job.check()
                if not line.startswith(b'data: '):continue
                if line[6:].strip()==b'[DONE]':break
                event=json.loads(line[6:])
                if 'error' in event:raise ValueError('模型上下文不足，请缩短材料。')
                parts.append(event.get('content',''));last=event
                if streaming and parts[-1]:
                    job.emit('delta',text=parts[-1])
                if len(parts)%24==0:job.emit('model_progress',tokens=len(parts),planning=False)
    except BaseException:
        close()
        raise
    text=''.join(parts).strip()
    if '<think>' in text:
        text=text.split('</think>')[-1].split('<think>')[0].strip()
    if prefix and text and not text.startswith(prefix):
        if not (prefix.startswith(chr(96)) and text.startswith(chr(96)*3)):
            text=prefix+text
    status='limit' if last.get('stop_type')=='limit' or last.get('stopped_limit') else 'done'
    if not getattr(job,'cpu_calls',None):job.cpu_calls=[]
    times=last.get('timings') or {}
    job.cpu_calls.append(dict(role='answer',text=text,status=status,
       input_tokens=last.get('tokens_evaluated',times.get('prompt_n',0)),output_limit=cap,reason_limit=0,
       generated=last.get('tokens_predicted',times.get('predicted_n',0)),timings=times,
       elapsed=round(time.monotonic()-start,3)))
    # Keep only the latest public prompt in this job. A short answer can be
    # explained as the next turn, reusing llama.cpp's cached prompt prefix.
    job.answer_messages = messages
    return text,status

def default_solve(job,d,context,checked=None,notes_only=False,prechecked=None):
    p=d['p']
    fill='填空' in d['q'][:10]
    facts=[];hints=[]
    if prechecked is not None:
        facts=prechecked.get('original_facts',[])
        hints=prechecked.get('hints',[])
    elif not notes_only and not getattr(job,'force_nanbeige',False) and not checked:
        if not p:
            api=domain.api_solution(d['stem']+'\n'+d['shared'])
            if api:
                agent.record(job,'verified_tool','Ascend C · 接口与数据流校验',api[1])
                return flow.outcome('',api[0],'Ascend C · 接口与数据流校验')
        calc,facts=formula.calculate(d)
        if calc:
            val,proof=calc
            agent.record(job,'verified_tool','数值 · 公式计算',proof)
            return flow.outcome(val if p else '',proof if p else val,'数值 · 公式计算')
        rule,hints=nb_v4.checked_tools(d)
        if rule:
            value,why,kind=rule
            agent.record(job,'verified_tool',kind,why)
            return flow.outcome(value,why,kind)
    if facts:agent.record(job,'derive','按题面参数计算中间量','\n'.join(facts))
    if not notes_only:context=context[:880]
    assembled='\n'.join(filter(None,[*facts,*hints,context]))
    messages=nb_v4.request(d,assembled,[],checked)
    job.cpu_cap=28 if p else 64 if fill else 640
    raw,status=generate(job,messages)
    if checked:return checked
    pick=''
    if p:
        spec=choice_output.question(d['q'])
        norm,err=choice_output.normalize(raw,spec) if spec else ('','invalid')
        if not err:_,pick=choice_output.split_answer(norm)
        if not pick:
            v=formula.scalar(raw)
            if v:pick=formula.match(p,*v)
        if not pick:status='review'
    return flow.outcome(pick,raw,PROFILES[ACTIVE][0]+' · CPU 本地推理',status=status if raw else 'review')
def install(key=None,remember=False):
    """Called on startup or while holding the single-job gate. The next solve loads the new GGUF."""
    global ACTIVE,MODEL,WEIGHTS,SYSTEM
    from importlib import import_module
    import routing
    if key is None:key=preferred()
    if not available(key):
        raise ValueError('未安装此模型或文件不完整，请运行 Setup.cmd 安装。')
    title,mod,system=PROFILES[key]
    router=import_module(mod)
    if remember:
        STATE.parent.mkdir(exist_ok=True)
        temp=STATE.with_suffix('.new')
        temp.write_text(key,'ascii')
        temp.replace(STATE)
    if key!=ACTIVE:close()
    WEIGHTS=BASE/'models'/MANIFEST[key]['name']
    SYSTEM=system
    MODEL=title+' · Q4_K_M · CPU'
    nanbeige.NAME=MODEL
    routing.NAMES['nanbeige']=MODEL
    nanbeige.ADAPTER_PATH='models/'+WEIGHTS.name
    nanbeige.installed=installed
    nanbeige.loaded=loaded
    nanbeige.close=close
    nanbeige.generate=generate
    agent.lookup=router.lookup
    agent.solve=partial(router.solve,sys.modules[__name__])
    ACTIVE=key
