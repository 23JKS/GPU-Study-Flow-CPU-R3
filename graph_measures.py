"""Closed, single-entry/single-exit CFGs. Handles numeric successor tables and named edge lists."""
import re,unicodedata
from collections import Counter
from cfg_tools import dominators,immediate
from kernel_tools import require
import formula

node=r'(?:[A-Za-z][A-Za-z0-9_]{0,19}|[0-9]{1,6})'
def field(s,label):
    values=set(re.findall(label+r'(?:节点|结点)?(?:为|是|=|:)?('+node+')',s))
    require(len(values)==1)
    return values.pop()

def read(s):
    require(len(s)<5200 and '→' in s and not re.search('省略|未列|另有|还有|部分边|反向边|[←↔⇒]|=>|删去|新增|添加|移除|断开|重定向|颠倒|修改|删除|未给|多个出口',s))
    a=field(s,'(?:入口|起点)');z=field(s,'(?:出口|终止点|终点)')
    require(a!=z)
    edges=[];declared=set()
    for row in re.split('[;。\\n]',s):
        if '→' not in row:continue
        row=re.sub(r'^(?:有向边|控制流边|后继表|后继关系|边集|边)(?:为|是|如下)?[:=]?','',row)
        fields=re.split('[,、](?='+node+'→)',row)
        for bit in fields:
            match=re.fullmatch(r'('+node+r')→(.*)',bit)
            require(match)
            u,b=match.groups()
            if b.startswith('{') and b.endswith('}'):
                require(u not in declared)
                declared.add(u)
                b=b[1:-1]
            if not b:require(u==z and u in declared)
            else:
                for v in re.split('[,、]',b):
                    require(re.fullmatch(node,v))
                    edges.append((u,v))
    nodes={i for edge in edges for i in edge}
    require(2<=len(nodes)<=64 and len(edges)==len(set(edges))<=256)
    require(not declared or declared==nodes)
    pred={k:set() for k in nodes};succ={k:set() for k in nodes}
    for u,v in edges:pred[v].add(u);succ[u].add(v)
    for g,root in [(succ,a),(pred,z)]:
        require(root in nodes)
        seen=set();todo=[root]
        while todo:
            n=todo.pop()
            if n not in seen:seen.add(n);todo.extend(g[n])
        require(seen==nodes)
    require(not pred[a] and not succ[z])
    return a,z,edges,pred,succ

def analyze(s):
    a,z,edges,pred,succ=read(s)
    dom=dominators(pred,a);post=dominators(succ,z)
    common=dom[z]
    require(post[a]==common)
    back=[(u,v)for u,v in edges if v in dom[u]]
    targets=[(u,v)for u,v in edges if u in common and v in common]
    joins={x:len(ps)for x,ps in pred.items()if len(ps)>1}
    facts=[f'{len(pred)} 个节点，{len(edges)} 条有向边。从 {a} 到 {z} 的每条路径必经的节点为出口的支配集 {{{", ".join(sorted(common))}}}，含两端共 {len(common)} 个。两端都属于该集合的边有 {len(targets)} 条。']
    if not re.search('深度优先|DFS|dfs',s):
        facts.append(f'按终点支配起点定义，回边 {len(back)} 条。'+', '.join(f'{u}→{v}' for u,v in back[:15]))
    goals=[]
    add=lambda v:goals.append(str(v))
    q=re.split('[。;\\n]',s.strip('。;\\n'))[-1]
    if re.search('起止点都必经|两端.*都.*必经',q) and '边数'in q:add(len(targets))
    elif re.search('必经节点数|恰被每条路径访问的节点数',q) and not re.search('不含|除外|除去|除了|中间|排除',q):add(len(common))
    elif re.search('回边',q) and re.search('条|数',q) and not re.search('深度优先|DFS|dfs|逆后序',s):add(len(back))
    elif re.search('(?:有向边|控制流边)(?:的)?(?:总数|数|有几条|共几条)',q):add(len(edges))
    phi=re.search(r'每个入度大于1的(?:基本块|节点)[^。，,]{0,15}?(?:放置|放入|安放)(\d{1,6})条[φϕΦ]',s)
    if phi and re.search('每个前驱',s) and '其他块不放' in s:
        k=int(phi[1])
        facts.append(f'合流点的入度为 {dict(sorted(joins.items()))}，共 {len(joins)} 个，φ 指令 {k*len(joins)} 条，输入数为 {k}×{sum(joins.values())}={k*sum(joins.values())}。')
        if re.search('输入项总数|输入总数',q):add(k*sum(joins.values()))
    m=re.findall(r'('+node+r')的(?:直接|立即)(后?支配)(?:节点|结点|者)',q)
    if len(m)==1 and m[0][0]in pred:
        x,kind=m[0]
        table=post if kind.startswith('后')else dom
        if table[x]-{x}:
            v=immediate(table,x)
            facts.append(f'{x} 的严格{kind}集合为 {sorted(table[x]-{x})}，最近者为 {v}。')
            add(v)
    if re.search('分别|依次|排除|改变|本身不计|不正确|错误|是否|或者|或是|不含|不计|并求|以及|哪些',q):goals=[]
    return goals,facts

def solve(d):
    s=unicodedata.normalize('NFKC',d['shared']+'\n'+d['stem'])
    s=re.sub(r'[ \t\r'+chr(96)+']|【[^】]+】','',s).replace('->','→')
    if '→' not in s:return None,[]
    try:goals,facts=analyze(s)
    except (KeyError,ValueError,IndexError):return None,[]
    p=d['p']
    if len(goals)==1:
        if p and not p['multiple'] and not p['selectFalse']:
            opts=[re.sub(r'(?<=\d)(?:个|条)$','',o['text'].strip())for o in p['options']]
            if len(set(opts))==len(opts) and goals[0] in opts and all(re.fullmatch(node,x)for x in opts):
                return (p['options'][opts.index(goals[0])]['letter'],'\n'.join(facts),'控制流图验算'),facts
        if not p and '填空'in d['q'][:12] and len(re.findall(r'_{2,}',s))==1:
            return (goals[0],'\n'.join(facts),'控制流图验算'),facts
    return None,facts
