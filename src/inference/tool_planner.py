"""The model chooses the operation and supplies its arguments in one constrained request.

Only tool descriptions are embedded. We never append a question to the index.
The unit/syntax guards limit numerical fields without making a tool choice.
"""
from functools import lru_cache
import json
import re
import unicodedata
import numpy as np

import r3_review
import operands
import callable_tools
import nanbeige_agent as events
import rag

# tool name -> display name, argument grammar, retrieval description
# n integer, e computed integer, d 1-3 dimensions, l vector, x expression, k KiB
METHODS = {
    'span':('字节地址跨度','访问元素个数:n,相邻首地址间距字节:n,每项字节:b','等步长读取若干数据，首尾字节所覆盖的地址跨度和首址距离'),
    'degrees':('控制流图出度求和','各类节点数列表:l,对应出度列表:l','根据基本块数量、分支、出口和后继数计算控制流边数'),
    'leading':('矩阵首地址间距','行下标:n,列下标:n,主维间距元素数:leading,每项字节:b,列主序为1否则0:flag','行主序或列主序矩阵，给定首地址间隔 lda 或 pitch，求字节偏移或线性下标'),
    'share':('按权重分配','任务总数:n,目标设备编号:device,设备编号顺序:l,对应速度顺序:l','具有不同吞吐量的多个处理器平分时间，按速度比例分配工作量'),
    'layout':('线性存储偏移','数组维度:d,坐标:d,字节数:b,列主序为1否则0:flag','多维数组行主序与列主序，坐标对应的元素线性下标与字节偏移'),
    'pool':('活跃线程重组','束宽:w,各束活跃人数列表:active,分别重组真假两路求合计为1仅活跃列表为0:flag','动态warp形成，多个线程束活跃lane合并到相同PC，最少需要几个线程束'),
    'bounds':('滑窗合法中心','输入长度:n,单边半径:n,步长:n','有效卷积不填充边界，滑动窗口中心下标的合法闭区间'),
    'steps':('网格步进','线程数:n,循环上界不含:n,下标步长:n,第几轮:n','网格步进循环，初始全局线程号，每次增加步长，各轮执行的线程数量'),
    'matmul':('矩阵乘法','输出行数M:n,输出列数N:n,内积长度K:n','矩阵相乘乘加次数、FMA、运算量和各输入元素复用次数'),
    'bitpath':('路径掩码','入口掩码:bits,各层谓词列表:m,每层真1假0列表:flags,位宽:n','分支活动掩码，多层谓词，判断真假路径。数值用 0x 或 0b 前缀'),
    'occupancy':('资源占用率','SM最大warp数:warps,SM最大块数:blocks,SM寄存器总数:r,SM共享总量KiB:k,每块线程数:n,每线程寄存器数:n,每块共享用量KiB:k,每束线程数:w',
                 'SM 理论 occupancy，受共享内存、块数、寄存器、warp 限制的最大驻留数'),
    'warp':('分配线程束','块数:n,每块线程:n,束宽:w','不足一束时线程块独立补齐，物理线程槽分配、浪费的线程槽数'),
    'coordinate':('线程坐标','块形状:d,线程坐标:d,束宽:w','threadIdx 与 blockDim 在一维二维三维块内的线性编号、warp 号与 lane 号'),
    'grid':('启动配置','网格块数各维:gridshape,每块线程各维:blockshape','CUDA 的 dim3 网格与块形状，已指定启动参数，求发射线程数'),
    'launch':('网格覆盖','数据各维按宽高顺序:extent,块各维按xy顺序:tile,每线程元素数:n','图像或矩阵网格补齐，边界线程数，最后一块有效线程、越界线程'),
    'divergent':('发散束计数','总线程:e,束宽:w,线程条件:x','判断分支条件，计算有多少 warp 内发生分歧或发散。线程号用 i'),
    'simd':('指令槽位','束宽:w,活跃人数列表:l,相应各段指令数列表:l','SIMD 利用率、分支路径串行、公共指令，计算发射和空闲指令槽数'),
    'bank':('存储体冲突','线程数:n,bank数:n,字步长:n','共享内存 bank conflict，步长按字计算，同字读取广播，计算几路冲突'),
    'traffic':('等距访存','字节每项:b,段大小:n,首下标:n,元素步长:n,线程数:n','全局内存地址跨度、等步长访问、合并事务和扇区数'),
    'gather':('分散访存','字节每项:b,段大小:n,访问下标列表:l','离散活跃线程集合或下标列表，合并访问段数和有效载荷比例'),
    'array':('内存容量','元素字节数:b,缓冲份数:n,各数组形状列表:a','数组、矩阵分块、双缓冲、共享内存容量字节数，形状如 [[8,9],[9,3]]'),
    'window':('输入窗口','输出尺寸:d,核尺寸:d,步长:n','卷积或滑窗输入覆盖范围，halo 复用与相邻块重叠量，给定输出和核'),
    'conv':('卷积输出形状','输入尺寸:d,核尺寸:d,步长:n,每边补零:n,膨胀率:n','卷积输入长宽高、卷积核尺寸、步幅求输出大小，未膨胀填1'),
    'filter1d':('序列卷积','输入向量:l,核向量:l,步长:n,翻转为1否则0:flag','给一维数组和权重值，求每个输出点，不补零'),
    'dot':('点积','左向量:l,右向量:l','矩阵行与列相乘，给出两个向量的值求内积'),
    'mask':('位掩码','位运算式:x,位宽:n','SIMT 活跃掩码与谓词，真分支位与、假分支补集。二进制写成 0b 开头'),
    'count':('枚举计数','范围长度:n,条件:x','下标 i 从 0 到范围长度减一，统计满足条件的线程数或循环活跃数'),
    'sumover':('枚举求和','范围长度:n,通项:x','把 i 从 0 起的各项加起来，如逐线程执行代价求和'),
    'series':('多个数值','算式:x','用逗号分隔的多个表达式，求有序数值或区间端点'),
    'bytes':('字节表达式','算式:x','内存空间、字节地址或字节偏移的计算式'),
    'percent':('自定义比值','算式:x','自定义比例、效率或百分比，输入分数值'),
    'calc':('自定义计算','算式:x','需要自由组合算式的其他计算，可使用 ceil floor min max sum gcd abs ceildiv'),
}
assert set(METHODS)==set(callable_tools.CATALOG)

@lru_cache(maxsize=1)
def descriptions():
    texts=[title+'。'+description for title,_,description in METHODS.values()]
    if not rag._ready:return None
    try:
        worker=rag._get_emb_server()
        return np.vstack([worker.embed_batch(texts[i:i+6])for i in range(0,len(texts),6)])
    except (OSError,RuntimeError,ValueError):
        return None

def shortlist(text):
    matrix=descriptions() if rag._ready else None
    query=rag._embed_query(text)if matrix is not None else None
    if not query:return list(METHODS)
    scores=matrix@np.asarray(query,dtype='float32')
    order=sorted(range(len(scores)),key=lambda i:(-float(scores[i]),i))
    names=list(METHODS)
    chosen=[names[i]for i in order[:5]]
    return list(dict.fromkeys(chosen+['calc','series','percent']))

def _quote(v):return json.dumps(v,ensure_ascii=False)
def parse_fields(name):return [v.split(':')for v in METHODS[name][1].split(',')]

LETTERS='ABCDEFGHIJKLMNOPQRSTUVWXYabcdefghijklmnopqrstuvwxyz'

def signature(name,letter,typed=None):
    items=parse_fields(name)
    parts=[]
    for i,(field,category) in enumerate(items):
        prefix=(letter+' '+METHODS[name][0]+'(' if i==0 else ',')+field+'='
        value=operands.field_value(typed or {},name,i)
        parts.append(_quote(prefix)+' '+(_quote(value) if value is not None else category))
    return ' '.join(parts)+' ")"'

def has_kernel(body):
    return ('{' in body and '}' in body) or chr(96)*3 in body


def dimensions(text):
    """Return an unambiguous ordered XY extent only when both axes are tagged."""
    s=unicodedata.normalize('NFKC',text)
    def unique(tag):
        hits=re.findall(r'(?i)(?<![a-z])(?:'+tag+r')\s*(?:为|是|=|:)?\s*(\d{1,7})(?!\d)',s)
        return int(hits[0]) if len(hits)==1 else None
    width,height=unique(r'宽度?|width'),unique(r'高度?|height')
    x,y=unique('x'),unique('y')
    if width and height and x and y and not re.search(r'(?i)(?<![a-z])z\s*=',s):
        return [width,height],[x,y]

def vectors(text):
    """Explicit numeric vectors can be copied verbatim instead of regenerated."""
    return [list(map(int,re.split(r'[,，、]',v)))for v in
       re.findall(r'\[\s*(\d{1,5}(?:\s*[,，、]\s*\d{1,5}){1,31})\s*\]',text)]

def grid_args(text):
    """Accept constant dim3 constructors referenced by one unambiguous CUDA launch."""
    dims={}
    for k,coords in re.findall(r'\bdim3\s+([a-zA-Z_]\w*)\s*\(\s*(\d{1,7}(?:\s*,\s*\d{1,7}){0,2})\s*\)\s*;',text):
        if k in dims:return
        dims[k]=list(map(int,coords.split(',')))
    uses=re.findall(r'<<<\s*(\w+)\s*,\s*(\w+)(?:\s*,[^;<>]*)?\s*>>>',text)
    if len(uses)!=1 or text.count('<<<')!=1:return
    for k in uses[0]:
        if k not in dims or len(re.findall(r'\b'+re.escape(k)+r'\b',text))!=2:return
    return tuple(dims[k]for k in uses[0])

def literal_vector(vals):
    return _quote(json.dumps(vals,separators=(',',':')))

def grammar(allowed,body):
    # Bound even pathological numeric repetition. Every field ends with a delimiter.
    normalized=unicodedata.normalize('NFKC',body)
    sizes={int(n)for n in re.findall(r'(?i)(?<![\d.])(\d{1,9})\s*KiB(?![a-z])',normalized)}
    sizes.update(int(n)*1024 for n in re.findall(r'(?i)(?<![\d.])(\d{1,7})\s*MiB(?![a-z])',normalized))
    # Copy scalar parameters from the source or ordinary units. Arithmetic
    # expressions remain open to newly computed constants.
    literals={int(t)for t in re.findall(r'(?<!\d)\d{1,10}(?!\d)',normalized)}
    numbers=sorted(literals|{0,1,2,4,8,16,32,64}) if len(literals)<34 else []
    digits=' | '.join(_quote(str(t))for t in numbers) if numbers else '"0" | [1-9] [0-9]{0,6}'
    kib=' | '.join(_quote(str(x))for x in sorted(sizes|{0}))if len(sizes)>=2 and len(sizes)<=15 else 'n'
    registers=sorted(k for k in literals if 1024<=k<=2**25)
    reg=' | '.join(_quote(str(x))for x in [0]+registers) if 0<len(registers)<12 else 'n'
    warp=' | '.join(_quote(str(x)) for x in sorted((literals&{1,2,4,8,16,32,64,128})|{32}))
    # Dimensional consistency is independent of method selection. Use explicit sizes,
    # including type widths, to narrow the field for bytes per scalar.
    elem={int(n)for n in re.findall(r'(?i)(?<![\d.])(\d{1,2})\s*(?:字节|B(?![a-z]))',normalized) if int(n) in (1,2,4,8,16)}
    widths={'float':4,'double':8,'half':2,'int':4,'fp32':4,'fp16':2,'fp64':8,'char':1}
    elem.update(widths[t] for t in re.findall(r'(?<![a-z])(?:float|double|half|int|fp16|fp32|fp64|char)(?![a-z0-9])',normalized.lower()))
    b=' | '.join(_quote(str(x)) for x in sorted(elem or {1,2,4,8,16}))
    # Distinguish explicitly tagged counts from widths and byte quantities.
    # These constraints apply to fields in the grammar. They never dispatch a tool.
    def counts(suffix):
        vals={int(x)for x in re.findall(r'(?i)(?<![.\d])(\d{1,8})\s*(?:个\s*)?(?:'+suffix+r')',normalized)}
        return ' | '.join(_quote(str(v)) for v in sorted(vals)) if 0<len(vals)<12 else 'n'
    types='\nwarps ::= '+counts(r'warps?(?![A-Za-z])|线程束')+'\nblocks ::= '+counts(r'blocks?(?![A-Za-z])|线程块|块(?!内存)')
    def tagged(pattern,source):
        values=sorted({int(n) for n in re.findall(pattern,source,re.I)})
        return ' | '.join(_quote(str(x))for x in values)if 0<len(values)<12 else 'n'
    tail=re.split(r'[。；;!?！？\n]',normalized.strip().rstrip('。；;!?！？'))[-1]
    types+='\ndevice ::= '+tagged(r'(?:GPU|CPU|设备|处理器|device)\s*(\d{1,4})(?!\d)',tail)
    types+='\nleading ::= '+tagged(r'(?<![a-z])(?:ld[a-z]|leading dimension)\s*(?:为|是|=|:)?\s*(\d{1,8})(?!\d)',normalized)
    shape=dimensions(body)
    grid=grid_args(body)
    lists=vectors(body)
    for tag,vals in [('gridshape',grid and grid[0]),('blockshape',grid and grid[1]),
                     ('extent',shape and shape[0]),('tile',shape and shape[1])]:
        types+='\n'+tag+' ::= '+(literal_vector(vals)if vals else'd')
    types+='\nactive ::= '+(literal_vector(lists[0])if len(lists)==1 else 'l')
    typed=operands.tagged(body)
    alternatives=[signature(k,LETTERS[i],typed)for i,k in enumerate(allowed)]
    alternatives.append('"0 放弃求值()"')
    if has_kernel(body):alternatives.append('"Z 代码检查()"')
    return 'root ::= ('+' | '.join(alternatives)+') "\\n"\nk ::= '+kib+'\nr ::= '+reg+'\nw ::= '+warp+'\nn ::= '+digits+types+'\nb ::= '+b+r"""
bits ::= "0x" [0-9A-Fa-f]{1,16} | "0b" [01]{1,64} | n
m ::= "[" bits ("," bits){0,5} "]"
flags ::= "[" [01] ("," [01]){0,5} "]"
flag ::= [01]
a ::= "[" d ("," d){0,5} "]"
e ::= n ( [*/+-] n ){0,3}
d ::= "[" n ("," n){0,2} "]"
l ::= "[" "-"? e ("," "-"? e){0,15} "]"
x ::= [0-9a-zA-Z.,+*/%<>=!&|^~()\x5b\x5d -]{1,95}"""

def decode(raw,allowed):
    if raw=='代码检查()':return 'cuda()'
    for name in allowed:
        title=METHODS[name][0]
        if not raw.startswith(title+'(')or not raw.endswith(')'):continue
        text=raw[len(title)+1:-1]
        fields=parse_fields(name);args=[]
        for i,(key,kind)in enumerate(fields):
            if not text.startswith(key+'='):raise ValueError('参数字段不符')
            text=text[len(key)+1:]
            if i<len(fields)-1:
                item,sep,text=text.partition(','+fields[i+1][0]+'=')
                if not sep:raise ValueError('参数缺失')
                text=fields[i+1][0]+'='+text
            else:item=text
            args.append(item)
        if name in ('divergent','sumover','count'):
            args[-1]=args[-1].replace('threadIdx.x','i').replace('lane','i')
        if name=='array':
            shapes=json.loads(args[-1])
            args[-1]=','.join('*'.join(map(str,shape))for shape in shapes)
        if name=='occupancy':
            args=[args[i] for i in (4,0,1,5,2,6,3,7)]
        return name+'('+','.join(args)+')'
    raise ValueError('无效调用')

def plan(cpu,job,body):
    allowed=shortlist(body)
    if grid_args(body):
        allowed=['grid']+[key for key in allowed if key!='grid']
    elif 'grid' in allowed:
        allowed=[key for key in allowed if key!='grid']
    job.check()
    events.record(job,'tool_candidates','本地语义检索候选','、'.join(METHODS[k][0]for k in allowed))
    docs='\n'.join(LETTERS[i]+'. '+METHODS[k][0]+' '+METHODS[k][2] for i,k in enumerate(allowed))
    docs+='\n0. 参数不足，放弃求值'
    if has_kernel(body):docs+='\nZ. 代码检查：执行 SIM 用例并验证 CUDA 核。'
    guide=('为课程题选择最合适的计算方法。按问题最后要求的目标量选择，只选一个。填入题干参数。'
           '二维列表按行列或坐标顺序对应，线程下标用i，乘号用*。未给的资源用量填0。默认束宽32。')
    goal=re.split('[。；;？?！!\\n]',body.rstrip('。？?！!'))[-1]
    msgs=[dict(role='system',content=guide),dict(role='user',content='【方法单选】'+body+'\n'+docs+'\n需要回答：'+goal+'。选择方法并填写参数。')]
    raw,status=r3_review.run(cpu,job,msgs,grammar(allowed,body),150,role='tool_plan')
    label,_,raw=raw.strip().partition(" ")
    try:
        if status!='done':raise ValueError('不完整')
        if label=='0' and raw=='放弃求值()':
            events.record(job,'abstain','模型选择独立作答','没有选择计算工具。')
            return 'skip()', 'done'
        if label=='Z' and has_kernel(body) and raw=='代码检查()':
            call='cuda()'
        elif label and label in LETTERS[:len(allowed)] and raw!='代码检查()':
            call=decode(raw,[allowed[LETTERS.index(label)]])
        else:
            raise ValueError('方法标识无效')
    except ValueError:
        events.record(job,'tool_plan','模型调用未完成',raw,False)
        return 'incomplete()', 'limit'
    events.record(job,'tool_plan','模型生成调用',raw)
    return call,'done'
