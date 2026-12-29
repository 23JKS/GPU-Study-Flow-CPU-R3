"""Numerical per-SM resource limits. Inputs are explicitly supplied by the model."""
from fractions import Fraction
from cuda_sim import require
from formula import ceil

def resource_table(threads,warps=None,max_threads=None,blocks=None,regs=None,rpt=None,
                   shared=None,per_block=None,width=32,reg_step=1,shared_step=1):
    require(0<threads<=1024 and 0<width<=128 and reg_step>0 and shared_step>0,'硬件参数范围')
    require((regs is None)==(rpt is None) and (shared is None)==(per_block is None),'资源上限与用量要成对提供')
    if warps is None and max_threads:warps=max_threads//width
    w=ceil(threads,width)
    limits={};usage={}
    for key,total,each,step in [('块数',blocks,1,1),('线程',max_threads,threads,1),('warp',warps,w,1),
        ('寄存器',regs,None if rpt is None else rpt*threads,reg_step),('共享内存',shared,per_block,shared_step)]:
        if total is not None:
            require(total>0 and each>=0,'资源量非法')
            if each:
                amount=ceil(each,step)*step
                usage[key]=amount
                limits[key]=total//amount
    require(limits,'未提供上限')
    b=min(limits.values())
    return dict(blocks=b,limits=limits,usage=usage,warps=w*b,active=b*threads,rate=Fraction(w*b,warps) if warps else None)
