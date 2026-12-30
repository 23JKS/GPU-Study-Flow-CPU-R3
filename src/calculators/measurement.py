"""Option-independent quantities; comparison is by physical dimension, not just matching digits."""
from dataclasses import dataclass
from fractions import Fraction
import re,unicodedata
from decimal import Decimal,localcontext,ROUND_HALF_UP
from math import prod

UNITS={'b':1,'byte':1,'bytes':1,'字节':1,'kib':1024,'mib':1024**2,'gib':1024**3,'tib':1024**4,
       'kb':1000,'mb':1000**2,'gb':1000**3,'tb':1000**4}
COUNTS={'个':'','个线程':'thread','线程':'thread','threads':'thread','thread':'thread','个线程块':'block','线程块':'block',
        '块':'block','个块':'block','blocks':'block','warp':'warp','warps':'warp','个warp':'warp','束':'warp',
        '路':'degree','路冲突':'degree','倍':'times','次':'times','条':'instruction','项':'element','个元素':'element','元素':'element',
        '个段':'sector','段':'sector','个扇区':'sector','扇区':'sector','拍':'cycle','周期':'cycle','个周期':'cycle','行':'row','列':'col','轮':'round'}
def norm(s):
    return re.sub(r'\s+','',unicodedata.normalize('NFKC',str(s))).replace('−','-').lower()
def num(v):
    if isinstance(v,Fraction)and v.denominator!=1:return str(v)
    return str(int(v))
def rounded(x,n):
    with localcontext()as ctx:
        ctx.prec=45
        d=Decimal(x.numerator)/Decimal(x.denominator)
        return Fraction(d.quantize(Decimal(1).scaleb(-n),rounding=ROUND_HALF_UP))

@dataclass(frozen=True)
class Result:
    tool:str
    value:object
    unit:str
    proof:str
    metrics:tuple=()
    def display(self):
        if self.unit=='rates':return ' → '.join(f'{float(v)*100:.6g}%'for v in self.value)
        if self.unit=='ratio':return f'{float(self.value)*100:.8g}%'
        if self.unit=='bytes':return f'{num(self.value)} B'
        if self.unit=='pair':return '、'.join(num(x)for x in self.value)
        if self.unit=='vector':return '['+', '.join(num(x)for x in self.value)+']'
        if self.unit=='interval':return '['+','.join(num(x)for x in self.value)+']'
        if self.unit in ('mask','text'):return self.value
        return num(self.value)
def parse(text,unit='',suffix=''):
    s=norm(text).strip('。.'+chr(96))
    if not s or len(s)>100:return None
    if unit=='rates':
        m=re.fullmatch(r'(?:从|由)?(\d+(?:\.\d+)?)%(?:到|至|→|->|,|、|变为|升至|下降至)(\d+(?:\.\d+)?)%',s)
        if m:return tuple(Fraction(v)/100 for v in m.groups())
        m=re.fullmatch(r'(?:均为|都是|维持|不变为)(\d+(?:\.\d+)?)%',s)
        return (Fraction(m[1])/100,)*2 if m else None
    if unit=='mask':
        if re.fullmatch(r'0x[0-9a-f]+',s):return int(s,16)
        if re.fullmatch(r'(?:0b)?[01]+',s):return int(s,2)
        return None
    if unit=='vector':
        if re.fullmatch(r'[\[(]-?\d+(?:[,、]-?\d+)*[\])]',s):
            return tuple(map(int,re.split('[,、]',s[1:-1])))
        return None
    if unit in ('pair','interval'):
        m=re.fullmatch(r'[\[(]?([+-]?\d+)(?:,|、|和|与|至|~|及)([+-]?\d+)[\])]?$',s)
        if not m:return None
        if unit=='interval'and (not s.startswith('[')or not s.endswith(']')):return None
        return int(m[1]),int(m[2])
    s=re.sub(r'(?<=\d),(?=\d{3}(?:\D|$))','',s)
    m=re.fullmatch(r'([+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:/\d+)?)([^0-9.,/\s]*)',s)
    if not m or len(m[1])>26:return None
    try:v=Fraction(m[1])
    except (ZeroDivisionError,ValueError):return None
    tag=m[2]or suffix
    if unit=='bytes':
        return v*UNITS[tag] if tag in UNITS else v if not tag else None
    if unit=='ratio':
        return v/100 if tag=='%' else v if not tag else None
    if tag and tag not in COUNTS:return None
    if tag and unit and COUNTS[tag] not in ('',unit):return None
    return v

_BYTE_LABELS = {s.lower():s for s in ('B','KiB','MiB','GiB','TiB','KB','MB','GB','TB')}

def requested_bytes(goal):
    """Read the requested output unit, not an input capacity quoted in the exercise."""
    hints = re.findall(
        r'(?:以|单位(?:为|是|[:=])?|按|多少|几|\()'
        r'([kmgt]i?b|bytes?|b|字节)(?![a-z0-9/])', norm(goal))
    tags = {'b' if t in ('byte','bytes','字节') else t for t in hints}
    return next(iter(tags)) if len(tags)==1 else ''

def byte_conversion(result,goal):
    """Return an exact conversion for an explicit storage unit."""
    if result.unit!='bytes':return ''
    tag=requested_bytes(goal)
    if not tag or UNITS[tag]==1:return ''
    scale=UNITS[tag]
    value=Fraction(result.value,scale)
    # Integer byte counts divided by these unit factors terminate in base 10.
    with localcontext() as ctx:
        ctx.prec=80
        text=format(Decimal(value.numerator)/value.denominator,'f')
        if Fraction(text)!=value:text=str(value)
    return f'{result.display()} ÷ {scale} = {text} {_BYTE_LABELS[tag]}'

def byte_choice(result,question):
    # Only a single primary byte quantity may use this path. The value of
    # a submetric alone cannot establish which quantity was requested.
    if not result or result.unit!='bytes' or result.metrics:return ''
    if not requested_bytes(question['stem']):return ''
    return match(result,question['p'],goal=question['stem'])

def match(result,p,precision=None,goal=''):
    if not p or p['multiple']or p['selectFalse']:return ''
    if re.search('不正确|错误的是|不符合|不能|除外|不可能|最接近|错误选项|except|incorrect',goal,re.I):return ''
    unit=result.unit
    val=parse(result.value,'mask')if unit=='mask'else result.value
    if val is None:return ''
    suffix=requested_bytes(goal) if unit=='bytes' else ''
    seen=[]
    for opt in p['options']:
        s=norm(opt['text'])
        other=parse(s,unit,suffix)
        if other is None:return ''
        eq=other==val
        if not eq and unit=='rates' and precision is not None:
            eq=tuple(rounded(v*100,precision)/100 for v in val)==other
        if not eq and unit=='ratio'and precision is not None and '.'in s:
            decimals=re.search(r'\.(\d+)',s)
            if decimals and len(decimals[1])==precision:
                scale=100 if s.endswith('%')else 1
                eq=rounded(Fraction(val)*scale,precision)==other*scale
        if eq:seen.append(opt['letter'])
    return seen[0]if len(seen)==1 else ''


def correspondences(result,question):
    """Only annotate numerical equality after planning. Never set or replace a model's pick."""
    p=question['p']
    if not p or p['multiple']or p['selectFalse']:return ''
    fields=list(result.metrics)
    if result.unit!='text':
        fields.append(('计算值',result.value,result.unit))
    hints=[]
    for title,value,unit in fields:
        t=Result(result.tool,value,unit,'')
        letter=match(t,p,question.get('precision'),question['stem'])
        if letter:
            amount=byte_conversion(t,question['stem']) or t.display()
            hints.append(f'{title} {amount} 与 {letter} 的数值等价')
    return '；'.join(hints)
