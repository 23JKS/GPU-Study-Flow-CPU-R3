"""Conservative source checks and optional CPU test cases for CUDA exercises."""
import json,re
from cuda_sim import simulate,Unsupported,require

def block_after(src,start):
    pos=src.find('{',start)
    require(pos>=0,'缺少核函数体')
    level=0
    for i in range(pos,len(src)):
        level+=(src[i]=='{')-(src[i]=='}')
        if level==0:return src[pos:i+1]
    raise Unsupported('大括号没有配对')

def strip_comments(src):
    return re.sub(r'//[^\n]*|/\*.*?\*/',' ',src,flags=re.S)

def kernel(src):
    text=strip_comments(src)
    start=re.search(r'__global__\s+(?:__\w+__\s*)?void\s+(\w+)\s*\(([^{};]*)\)\s*\{',text)
    if start:
        return start[1],start[2],block_after(text,start.end()-1)
    snippet=re.search(chr(96)*3+r'(?:cuda|cpp|c\+\+|c)?\s*\n(.*?)'+chr(96)*3,text,re.S|re.I)
    if snippet:return '',None,snippet[1]
    return '',None,re.sub(r'^\s*(?:模拟参数|SIM)\s*[:：]?\s*\{.*\}\s*$','',text,flags=re.M)

def static_checks(src):
    text=strip_comments(src)
    found=[]
    for left,right in [('(',')'),('[',']'),('{','}')]:
        if text.count(left)!=text.count(right):found.append(f'{left} 与 {right} 的数量不一致。')
    f,args,body=kernel(text)
    if f:
        for launch in re.finditer(r'\b'+re.escape(f)+r'\s*<<<(.{1,240}?)>>>\s*\(([^()]*)\)',text,re.S):
            if not re.search('[()]',launch[1]):
                dims=launch[1].split(',')
                if len(dims)<2 or len(dims)>4:found.append('启动配置需要网格和块两个参数，可再指定动态共享内存和流。')
                if len(dims)>1 and dims[1].strip().isdigit()and int(dims[1])>1024:found.append('一维线程块大小超过 1024。')
            if args.strip()not in ('','void')and '('not in args and '='not in args:
                if len(launch[2].split(','))!=len(args.split(',')):found.append('核函数声明和调用实参数量不一致。')
    if re.search(r'\bif\s*\([^;{}]*threadIdx[^;{}]*\)\s*(?:\{\s*)?__syncthreads',body):
        found.append('块屏障受线程号控制，请确认所有线程在同一轮到达。')
    if re.search(r'if\s*\([^;{}]*\)\s*\{?\s*return\s*;',body.split('__syncthreads')[0])and '__syncthreads'in body:
        found.append('屏障之前有条件退出，检查尾块参与协作加载和同步的线程范围。')
    smem=re.findall(r'__shared__\s+\w+\s+(\w+)\s*\[',body)
    for name in smem:
        if '__syncthreads'not in body and '__syncwarp' not in body and re.search(r'\b'+name+r'\s*\[[^\]]+\]\s*=',body):
            found.append(f'共享数组 {name} 有写入但未见同步，跨线程读取时可能存在竞争。')
    if re.search(r'threadIdx\.x',body)and 'blockIdx'not in body and re.search(r'<<<\s*[2-9]\d*\s*,',text):
        found.append('启动了多个块，但核内没有使用块号，检查各块是否会重复处理相同元素。')
    for call in re.finditer(r'\b(cudaMemcpy(?:Async)?)\s*\(([^();]+)\)',text):
        n=len(call[2].split(','))
        if n not in ((4,5)if call[1].endswith('Async')else (4,)):found.append(call[1]+' 参数数量不符合接口约定。')
    return list(dict.fromkeys(found))

def spec(text):
    m=re.search(r'(?im)^[ \t]*(?:模拟参数|SIM)[ \t]*[:：]?[ \t]*(\{[^\n]+\})[ \t]*$',text)
    if not m:return None
    payload=json.loads(m[1])
    require(isinstance(payload,dict) and 'block'in payload,'请在模拟参数中提供 block')
    require(not set(payload)-{'block','grid','arrays','params','expected'},'存在未支持的模拟参数')
    for group in ['arrays','params','expected']:
        v=payload.get(group,{})
        require(isinstance(v,dict)and len(v)<=32,'数组或参数数量超限')
        for k,a in v.items():
            require(re.fullmatch(r'[a-zA-Z_]\w{0,47}',k),'变量名无效')
            if group=='params':require(type(a)in (int,float),'标量参数类型错误')
            else:require(isinstance(a,list)and all(t is None or type(t)in (int,float)for t in a),'数组只能由数字或 null 构成')
    return payload

def check(source,params_text='',cancel=None):
    """Return diagnostics, never a success certificate for an arbitrary kernel."""
    report=[]
    try:
        warnings=static_checks(source)
        report.extend('静态提示：'+s for s in warnings)
        cfg=spec(params_text+'\n'+source)
        if cfg is None:
            if not warnings:report.append('静态扫描未发现已覆盖的常见问题。')
            report.append('未提供模拟参数，仅做静态检查，未验证运行结果。')
        else:
            expected=cfg.pop('expected',{})
            name,args,code=kernel(source)
            if args is not None:
                for decl in args.split(','):
                    var=re.findall(r'[a-zA-Z_]\w*',decl)
                    if not var or var==['void']:continue
                    bucket='arrays'if '*'in decl or '['in decl else 'params'
                    require(var[-1]in cfg.get(bucket,{}),'缺少形参 '+var[-1])
            result=simulate(code,cancel=cancel,**cfg)
            report.append(result.summary())
            for k,arr in result.arrays.items():
                if arr!=cfg.get('arrays',{}).get(k)or k in expected:
                    report.append(k+' = '+str(arr[:32])+(' …'if len(arr)>32 else ''))
            for k,target in expected.items():
                actual=result.arrays.get(k)
                if actual is None:report.append(f'未声明待检查的数组 {k}。')
                elif actual!=target:
                    j=next((i for i,(x,y)in enumerate(zip(actual,target)) if x!=y),min(len(actual),len(target)))
                    report.append(f'{k} 与期望输出不一致，首个差异在下标 {j} 或对应边界。')
                elif result.issues:report.append(k+' 在本次调度下与期望值相同，但存在上述问题。')
                else:report.append(k+' 在该测试输入下与期望值一致。')
    except (ValueError,ArithmeticError,TypeError,KeyError,RecursionError,IndexError)as e:
        report.append('模拟未完成：'+(str(e)[:140]if isinstance(e,Unsupported)else '请核对代码子集、数值范围和单行 JSON 模拟参数。'))
    return '\n'.join(report)+'\n仅作 CPU 教学检查，不包含真实编译、完整 C++ 类型语义或 GPU 性能验证。'

def requested(raw,shared):
    return bool(re.search(r'^\s*(?:【(?:CUDA)?(?:检查|模拟|验算)】|(?:CUDA\s*)?(?:检查|模拟|验算)(?:下列|下面|此段|这段)?(?:CUDA)?(?:核函数|代码)|(?:模拟参数|SIM)\s*[:：]?\s*\{)',raw,re.I)
                or re.search(r'(?im)^(?:模拟参数|SIM)\s*[:：]?\s*\{',shared+'\n'+raw))

def inspect_output(raw,q,shared,job):
    if not re.search(r'__global__|threadIdx\.|__syncthreads\(|cudaMemcpy(?:Async)?\(',raw):return raw
    if not re.search(r'__global__|'+chr(96)*3,raw):return raw
    summary=check(raw,shared+'\n'+q,job.check)
    return raw+'\n\n程序检查\n'+summary
