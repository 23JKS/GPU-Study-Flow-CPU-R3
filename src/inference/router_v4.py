"""V4 CPU experiment: certified tools, budgeted retrieval and independent numeric prediction."""
import re,sys,math,time
import route_r2 as r2
import adaptive, adaptive_decode, numeric_reader, quantities, api_types
import nanbeige, nanbeige_agent as agent, flow, nb_v4, domain, formula, choice_output

VALUE_CHECK=True
CONCEPT_LIMIT=3
def sheet(text,notes):
    """Only finalize a fully specified numerical scope. Other facts stay as hints."""
    if not re.search('【大题】|求|计算',text):return
    if re.search(r'写(?:出|一段|核|主机)|编写|证明|举例|修正|修改.*代码|纠错|画出|伪代码|列出所有|比较两种|实现.{0,16}核',text):return
    if len(notes)!=1:return
    s=formula.norm(text);record=notes[0]
    if record.startswith('逐步FP32舍入') and '最近偶数' in text and re.search(r'单精度|fp32|binary32',s):
        r=re.search(r'([a-z])=2\^(\d+)[,、]([a-z])=(-?\d+)[,、]([a-z])=-2\^(\d+)',s)
        if r and len({r[1],r[3],r[5]})==3 and re.search(r'归约|分组|相加|加法|[a-z]\+[a-z]',s) and not re.search('乘法|误差上界|十六进制|位图',s):
            x,y,z=r[1],r[3],r[5]
            a=2**int(r[2]);b=formula.fp32(int(r[4]))
            if abs(b)>2**24:return
            f=formula.fp32
            details=f'({x}+{y})+{z}={f(f(a+b)-a):g}，{x}+({y}+{z})={f(a+f(b-a)):g}，({x}+{z})+{y}={b:g}。逐步按最接近值、相同距离时取偶。改变归约树会改变中间舍入，不能保证两种分组得到相同结果。'
            return 'IEEE FP32 逐次舍入',record+details
    if record.startswith('实序列频谱') and re.search('一维|1d',s) and '常规' in s and not re.search('多维|二维|步长为[2-9]|指定行距',s) and '字节' in record:
        return '实数变换布局',record
    if record.startswith('最小块长') and 'fp32'in s and re.search('一行|每行',s) and not re.search('访存效率|吞吐|总行数|加速比',s):
        return 'Softmax 有效区与流量',record
    if record.startswith('独立引擎无额外开销') and 'ms'in s and re.search('独立|单独',s) and re.search('足够|充足|无限',s) and not re.search('冲突|传输总量|优先级',s):
        return '流水阶段时序',record
    if record.startswith('按有效读写量') and re.search(r'10\^9|十进制',s) and re.search('浮点|flop',s) and not re.search('峰值|占比|roofline|极限',s):
        return '载荷和浮点运算量',record
    if record.startswith('逐轴上取整') and not re.search('修改|旋转|翻转|字节|内存|缓存|分配|核函数|不同形状|行距',s):
        if re.search('偏移|坐标|下标',s) and '元素偏移' not in record:return
        if '混合束' in record and (re.search('行覆盖|哪几行|混合',s) or ('warp' in s and '末块'in s)):
            _,b=quantities.parse_launch(s)
            if not b or len(b)!=2 or 32%b[0]!=0:return
            record+=f' x 方向每行 {b[0]} 人，每个完整的 32 人束顺序覆盖 {32//b[0]} 行，末块中先按有效行、再按列界统计。'
        return '多维网格裁剪',record
    if record.startswith('步长为') and '仿射写入' in record and not re.search('负载均衡|改为|带宽|耗时|二维|冲突',s):
        return '网格步进展开',record
    if record.startswith('每块 ') and '各自允许块数' in record and not re.search('理论峰值|如何|原因|优劣|证明|建议|选择|改用|分配粒度为',s):
        if re.search('改为|降至|增加|减少|调至|改成',s) and '改为' not in record:return
        if re.search('每线程寄存器|最多分配',s) and '寄存器上限' not in record:return
        return '资源限制验算',record
    if record.startswith('按线性号取模') and '有效' in s and '发射' in s and not re.search('改为|变化|重组|改进',s):
        return '按束枚举分支',record

def plan(d):
    p=d['p'];text=d['stem']+'\n'+d['shared']
    if p:
        import graph_measures,schedule_measures
        for fn in (graph_measures.solve,schedule_measures.solve):
            solution,notes=fn(d)
            if solution:return dict(solution=solution)
    if not p:
        a=api_types.solve(text)
        if a:return dict(solution=(*a,'昇腾接口校验'))
    typed,checks=quantities.solve(d)
    classic,notes=formula.calculate(d)
    if typed and classic and typed[0]!=classic[0]:
        return dict(facts=[],conflict=True)
    if typed:
        val,why,kind=typed
        return dict(solution=(val,why,'参数验算 · '+kind))
    if classic:return dict(solution=(*classic,'公式验算'))
    if not p and not re.search('填空',d['q'][:12]):
        for priority in [checks,notes]:
            result=sheet(text,priority)
            if result:
                kind,detail=result
                return dict(solution=(detail,detail,'分项计算 · '+kind))
    rule,hints=nb_v4.checked_tools(d)
    if rule:return dict(solution=rule)
    return dict(facts=list(dict.fromkeys(notes+checks)),original_facts=notes,hints=hints)

def try_plan(d):
    if '_probe' not in d:
        try:d['_probe']=r2.extend(d,plan(d))
        except (ValueError,TypeError,IndexError,ZeroDivisionError,OverflowError,KeyError):
            d['_probe']=dict(facts=[],conflict=True)
    return d['_probe']

def lookup(job,query,original,automatic=False):
    d=job.parsed
    if d.get('_auto_route') and not getattr(job,'force_nanbeige',False):
        direct=try_plan(d).get('solution')
        if direct:
            agent.record(job,'route','本机工具优先','已取得可提交的结果，跳过通用文档检索。')
            return []
        result=r2.prefer_lookup(job,d,query,original,automatic,'v4')
        if result is not None:return result
        # For unfrozen numerical completion, examples from the course can introduce
        # unrelated numbers. Use the problem and independently computed facts only.
        if not d['p'] and adaptive.classify(d).task=='fill' and not domain.cann(d['stem']):
            agent.record(job,'route','数值填空','使用原始题目和计算记录，省去外部例题。')
            return []
    k=CONCEPT_LIMIT if d['p'] and not domain.cann(original) and not numeric_reader.targets(d) else 3
    if not k:
        agent.record(job,'route','概念题短提示','按验证集选择关闭普通检索。')
        return []
    items=domain.lookup(job,query,original,automatic=automatic,limit=k)
    job.retrieval_rows=items
    return items

def pack(job,context,limit=880):
    """Split the text allowance between passages; end each at a sentence boundary if possible."""
    refs=getattr(job,'retrieval_rows',[])
    if not refs or agent.snippets(refs)!=context:return context[:limit]
    if len(context)<=limit:return context
    packed=[]
    for i,v in enumerate(refs):
        current=len(agent.snippets(packed))
        allowance=(limit-current)//(len(refs)-i)
        head=len(v['id'])+len(v['title'])+5
        budget=max(0,allowance-head)
        if budget<58:continue
        body=v['body'][:budget]
        end=max(body.rfind('。'),body.rfind('. '),body.rfind('；'))
        if len(v['body'])>budget and end>=budget*.58:body=body[:end+1]
        packed.append(dict(v,body=body))
    return agent.snippets(packed)[:limit]

def solve(cpu,job,d,context,checked=None,notes_only=False):
    p=d['p'];e={}
    custom=notes_only or getattr(job,'force_nanbeige',False) or checked or not d.get('_auto_route')
    if not custom:
        e=try_plan(d)
        if e.get('solution'):
            val,proof,kind=e['solution']
            agent.record(job,'verified_tool',kind,proof)
            return flow.outcome(val if p else '',proof if p else val,kind)
    facts=e.get('facts',[]);hints=e.get('hints',[])
    if facts:agent.record(job,'derive','本机数值检查','\n'.join(facts))
    if e.get('conflict'):agent.record(job,'abstain','公式不适用','未能确认参数，转给模型。',False)
    if checked:
        return cpu.default_solve(job,d,context,checked,notes_only)
    if custom:return cpu.default_solve(job,d,context,None,True)
    # Preserve direct V4 input for standard multiple choice, including existing
    # short contextual evidence and the original presentation order.
    if p:
        vals=numeric_reader.targets(d) if VALUE_CHECK and not domain.cann(d['stem']) else None
        if vals and re.search(r'which (?:of|block)|which.*(?:maximi|best|highest)|下列|以下.*哪|选项|哪个.*最',d['stem'],re.I):
            vals=None
        if vals:
            txt,pick=numeric_reader.read(cpu,job,d,vals,budget=192,facts=e.get('derived',[]))
            if pick:
                agent.record(job,'value_match','独立求值后匹配','模型未看到选项，返回数值与一个选项精确匹配。')
                return flow.outcome(pick,txt,cpu.ACTIVE.upper()+' · 独立求值')
            job.cpu_calls[-1]['role']='value_probe'
            agent.record(job,'fallback','恢复快速版','独立计算没有唯一匹配，按完整题面和原检索资料重新直答。',False)
        if e.get('derived'):e=dict(e,original_facts=facts)
        final=cpu.default_solve(job,d,context,prechecked=e)
        if final.get('status')!='done' or not final.get('pick'):
            job.cpu_calls[-1]['role']='format_probe'
            answer,raw,stop=r2.constrained(cpu,job,d,context[:820])
            agent.record(job,'retry','选项格式校验','按实际选项范围重新生成，单选只能返回一个字母。')
            return flow.outcome(answer,raw,cpu.ACTIVE.upper()+' · 受限选项',status=stop if answer else 'review')
        return final
    decision=adaptive.classify(d)
    if not decision.think:
        return cpu.default_solve(job,d,pack(job,context),prechecked=e)
    # Longer tasks and numeric blanks keep V4's bounded two-pass reader.
    evidence=pack(job,context,640)
    if decision.task=='fill' and not domain.cann(d['stem']):evidence=''
    messages=adaptive.instruction(decision,d,facts,hints,evidence,False)
    raw,status=adaptive_decode.generate(cpu,job,messages,decision,None)
    return flow.outcome('',raw,cpu.ACTIVE.upper()+' · '+decision.mode,status=status if raw else 'review')
