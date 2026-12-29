"""Blind value inference, followed by conservative option binding. No gold or document access."""
import math,re,unicodedata
from fractions import Fraction
import adaptive,adaptive_decode
from dataclasses import dataclass
def scalar(v):
    s=unicodedata.normalize('NFKC',v).strip().strip(chr(96)).strip().rstrip('。').replace('−','-')
    s=re.sub(r'(?<=\d),(?=\d{3}(?:\D|$))','',s)
    m=re.fullmatch(r'\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:/\d+)?)\s*(%|(?:[KMGT]i?)?B(?:/s)?|ms|ns|us|μs|字节|个线程|个线程块|个warp|线程|块|路|项|个|拍|次|条|轮|行|列|束|段|周期|个元素|个扇区|个周期)?',s)
    if not m or len(m[1])>22:return None
    try:x=Fraction(m[1])
    except (ValueError,ZeroDivisionError):return None
    unit={'字节':'B','us':'μs','个周期':'周期'}.get(m[2],m[2] or '')
    return x,unit
def targets(d):
    p=d.get('p')
    if not p or p['multiple'] or p['selectFalse'] or re.search('不正确|错误的是|选错|除外|不可能|选项|字母|下列.*(?:符合|哪些)',d['stem']):return None
    vals=[scalar(x['text'])for x in p['options']]
    if len(vals)<3 or not all(vals):return None
    if len({u for x,u in vals})!=1 or len(set(vals))!=len(vals):return None
    return {x:o['letter'] for (x,u),o in zip(vals,p['options'])},vals[0][1]
def bind(values,text):
    if not values:return ''
    nums,unit=values
    v=scalar(text)
    if not v:return ''
    x,y=v
    if unit and y and unit!=y:return ''
    return nums.get(x,'')
def read(cpu,job,d,values,budget=192,facts=None):
    stem=re.sub(r'^\s*【[^】]*】\s*','',d['stem'])
    q='【填空】'+stem.rstrip('？?。')+'，结果为 ____'+values[1]+'。'
    view=dict(d,p=None,stem=q,q=q)
    plan=adaptive.Plan('独立计算',budget,48,'fill')
    prompt=adaptive.instruction(plan,view,facts or [],[],'',False)
    txt,status=adaptive_decode.generate(cpu,job,prompt,plan,None)
    return txt,bind(values,txt) if status=='done' else ''
