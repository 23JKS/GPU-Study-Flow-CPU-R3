"""Reusable typed literals for the model-selected call. This module never selects a tool or an answer."""
import re,json,unicodedata
from math import prod
from quantities import parse_launch
from measurement import norm

def number(s,*patterns):
    candidates={int(v)for p in patterns for v in re.findall(p,s)if len(v)<=9}
    if len(candidates)==1:return candidates.pop()

def extent(s,label):
    sets=set()
    for v in re.findall(r'(?:'+label+r')(?:的)?(?:形状|尺寸|大小|维度|长宽)?(?:为|是|=|:)?\(?(\d{1,6}(?:[×x*,]\d{1,6}){0,2})',s):
        sets.add(tuple(map(int,re.split('[×x*,]',v))))
    if len(sets)==1:return list(sets.pop())

def axes(s,label):
    matches=re.findall(r'(?:'+label+r')宽(?:度)?(?:为|=)?(\d{1,7})[,、]?高(?:度)?(?:为|=)?(\d{1,7})',s)
    return list(map(int,matches[0])) if len(matches)==1 else None

def tagged(text):
    """Capture named dimensions, explicit units, literal arrays, and launch syntax."""
    s=re.sub(r'【[^】]+】','',norm(text))
    if len(s)>5000:return {}
    result={}
    def put(tag,value):
        if value is not None and value!=[]:
            result[tag]=json.dumps(value,ensure_ascii=False,separators=(',',':'))if not isinstance(value,str)else value
    g,b=parse_launch(s)
    b=b or extent(s,'blockdim|block|块|线程块')
    if b and all(0<n<=1024 for n in b) and prod(b)<=1024:
        put('blockdims',b);put('blocksize',prod(b))
    thread=number(s,r'每(?:个)?(?:线程)?块(?:中|内)?(?:有|含有|含|大小为|使用)?(\d+)个?线程(?!束|块)',r'(?:blocksize|threadsperblock)(?:为|=|:)(\d+)')
    put('blocksize',thread)
    groups=number(s,r'(?:网格|网格中|grid)(?:包含|含|共有|有|包括|=)?(\d+)个?(?:线程)?块',r'(?:发射|启动|共|共计)(\d+)个?(?:线程)?块')
    if g and all(0<i<10**7 for i in g):groups=prod(g)
    put('gridcount',groups)
    coord=extent(s,'threadidx|线程坐标|块内线程')
    if coord and b and len(coord)==len(b):put('position',coord)
    width=number(s,r'(?:线程束|warp|束)(?:宽度?|size|大小)(?:是|为|=|:)?(\d+)',r'(\d+)个?线程(?:为|组成|构成)一个?(?:warp|线程束)')
    if width and 1<=width<=128:put('width',width)
    put('register',number(s,r'每(?:个)?线程(?:使用|占用|分配|需要|用|所需)?(\d+)个?(?:32位)?寄存器'))
    smem=re.findall(r'(\d{1,8})kib',s)
    if len(smem)==2:
        put('kcapacity',max(map(int,smem)));put('krequest',min(map(int,smem)))
    seg=number(s,r'(?:大小为|每段|每段大小|段大小|段长|扇区大小|事务大小|区段大小)(?:为|=|:)?(\d+)(?:b|字节)',r'(\d+)(?:b|字节)(?:的)?(?:段|扇区|区段|事务)')
    if seg:put('sector',seg)
    put('laneCount',number(s,r'(\d+)个?(?:个)?(?:连续)?(?:lane|线程)(?:同时|各|分别|访问|读|写|参与)'))
    put('banks',number(s,r'(\d+)个?bank',r'bank数(?:为|=|:)?(\d+)'))
    put('byteStep',number(s,r'(?:步长|间隔|间距|相距|跨度)(?:是|为|=|:)?(\d+)(?:b|字节)'))
    put('itemSize',number(s,r'每(?:个)?(?:数据|元素|数|项|字)(?:大小|宽度)?(?:为|占|是|=|:)?(\d+)(?:b|字节)'))
    put('padding',number(s,r'(?:单侧填充|每边填充|padding)(?:是|为|=|:)?(\d+)'))
    if re.search('无填充|不填充|valid卷积',s):put('padding',0)
    stride=number(s,r'(?:步长|步幅)(?:均为|是|为|=|:)?(\d+)')
    put('stride',stride)
    radius=number(s,r'半径(?:为|=|是)?(\d+)')
    put('radius',radius)
    if radius is not None:put('diameter',[2*radius+1])
    length=number(s,r'(?:长度|数组长|向量长|(?<![a-z])n=)(?:为|是|=)?(\d+)')
    if length:put('length',length);put('lengthdims',[length])
    count=number(s,r'每个?线程(?:连续|至多|最多|一次|负责|处理|计算|覆盖)*(\d+)个?(?:元素|项)')
    if re.search('每个?线程(?:连续|至多|最多)?(?:负责|处理|计算|覆盖)[两二]个?(?:元素|项)',s):count=2
    put('work',count)
    put('turn',number(s,r'第(\d+)(?:次|轮)',r'(?:执行|迭代|运行)(\d+)(?:轮|次)'))
    dims=re.findall(r'(?<!\d)(\d{1,6})[×x*](\d{1,6})(?!\d)',s)
    if len(dims)==2 and dims[0][1]==dims[1][0]:
        put('matrixM',int(dims[0][0]));put('matrixK',int(dims[0][1]));put('matrixN',int(dims[1][1]))
    for name,label in [('input','输入|图像'),('out','输出'),('filter','核|卷积核|模板|滤波器')]:
        v=axes(s,label)
        pairs=re.findall(r'(\d{1,6})[×x*](\d{1,6})(?:个|的)?(?:'+label+r')',s)
        if len(pairs)==1:v=list(map(int,pairs[0]))
        if v:put(name+'shape',v)
    qty=number(s,r'(\d+)个?连续输出',r'(?:连续|产生|负责)(\d+)个?输出')
    if qty:put('outshape',[qty])
    masks=re.findall(r'0x[0-9a-f]{1,16}|0b[01]{1,64}|(?<!\d)[01]{4,64}(?!\d)',s)
    if len(masks)>=2:
        def literal(v):return v if v.startswith(('0x','0b'))else'0b'+v
        put('initialbits',literal(masks[0]));put('predicates','['+','.join(map(literal,masks[1:]))+']')
        put('bitlength',(len(literal(masks[0]))-2)*(4 if masks[0].startswith('0x')else 1))
    vecs=re.findall(r'[\[(](-?\d{1,6}(?:[,、]-?\d{1,6}){1,30})[\])]',s)
    if len(vecs)==2:
        for name,v in zip(('leftvec','rightvec'),vecs):put(name,list(map(int,re.split('[,、]',v))))
    return result

# Contract fields with explicit types may be copied verbatim. An unconstrained
# arithmetic expression remains available even when the question has tagged data.
FIELDS={
 'warp':('gridcount','blocksize','width'),
 'grid':(None,'blockdims'),
 'coordinate':('blockdims','position','width'),
 'occupancy':(None,None,None,'kcapacity','blocksize','register','krequest','width'),
 'launch':('lengthdims','blockdims','work'),
 'array':('itemSize',None,None),
 'traffic':('itemSize','sector',None,None,'laneCount'),
 'gather':('itemSize','sector',None),
 'bank':('laneCount','banks',None),
 'bounds':('length','radius','stride'),
 'window':('outshape','filtershape','stride'),
 'conv':('inputshape','filtershape','stride','padding',None),
 'dot':('leftvec','rightvec'),
 'filter1d':('leftvec','rightvec','stride',None),
 'matmul':('matrixM','matrixN','matrixK'),
 'bitpath':('initialbits','predicates',None,'bitlength'),
 'steps':(None,None,None,'turn'),
 'span':('laneCount','byteStep','itemSize'),
}
def field_value(typed,method,index):
    keys=FIELDS.get(method,())
    if not keys or index>=len(keys):return None
    key=keys[index]
    if key=='filtershape' and 'diameter'in typed and key not in typed:key='diameter'
    return typed.get(key)
