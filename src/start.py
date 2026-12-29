"""Local practice profile. Use GPU-离线资料.html for reading without running a model."""
from pathlib import Path
import os,sys,ipaddress,argparse
src=Path(__file__).resolve().parent
base=src.parent
# Pin imports to this installation rather than any active Python environment.
sys.path[:0]=[str(src/k) for k in ('flow','inference','retrieval','course','calculators','web')]
os.environ.update(CUDA_VISIBLE_DEVICES="-1",GGML_VK_VISIBLE_DEVICES="-1",LLAMA_ARG_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
for k in ("HTTP_PROXY","HTTPS_PROXY","ALL_PROXY","http_proxy","https_proxy","all_proxy"):
    os.environ.pop(k,None)
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",
                  NO_PROXY="*",GPU_FLOW_NANBEIGE_PROFILE="v4",GPU_FLOW_NANBEIGE=str(base),GPU_FLOW_KB=str(base),GPU_FLOW_RUNTIME=str(base),GPU_KB_USE_GPU="0",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
def loopback(host):
    if isinstance(host,bytes):host=host.decode('ascii','replace')
    if host in ('localhost',None):return True
    try:return ipaddress.ip_address(host).is_loopback
    except ValueError:return False
def restrict(event,args):
    if event in ("socket.connect","socket.sendto","socket.bind"):
        addr=args[1]
        if isinstance(addr,tuple) and not loopback(addr[0]):
            raise PermissionError("离线练习只允许本机连接。")
    if event in ('socket.getaddrinfo','socket.gethostbyname','socket.gethostbyaddr') and not loopback(args[0]):
        raise PermissionError("离线练习只允许本机域名解析。")
sys.addaudithook(restrict)

import cpu_engine as bridge
import routing,app,nanbeige
def capabilities():
    return dict(preferred='nanbeige',
        ready=dict(nanbeige=nanbeige.installed(),local=False,codex=False,deepseek=False,antigravity=False),
        models=dict(nanbeige=nanbeige.NAME,local='',codex='',deepseek='',antigravity=''),
        efforts={},saved=False,offline=True,active=bridge.ACTIVE,backends=bridge.options())
class LocalChain(routing.Chain):
    def __init__(self,job,first):
        if first not in ('nanbeige','local'):raise ValueError('本工作台仅允许本地推理。')
        super().__init__(job,'nanbeige')
class Handler(app.Handler):
    def do_GET(self):
        path=app.urlparse(self.path).path
        if not self.ok():return self.reply({},403)
        if path.startswith('/settings'):return self.reply({},404)
        return super().do_GET()
    def do_POST(self):
        if self.path.startswith('/api/') and self.path not in ('/api/unload','/api/backend'):
            return self.reply({'error':'离线模式已禁用在线服务和模型设置。'},403)
        return super().do_POST()
    def handle_job(self,key,d):
        if d.get("provider") not in (None,"local","nanbeige"):
            return self.reply({"error":"仅支持本机工作台。"},403)
        if d.get('backend',bridge.ACTIVE)!=bridge.ACTIVE:
            return self.reply({'error':'其他页面已经切换模型。请刷新后再提交。'},409)
        d['provider']='nanbeige'
        return super().handle_job(key,d)
def install(key=None):
    app.Handler=Handler
    routing.Chain=LocalChain
    routing.capabilities=capabilities
    if '--nanbeige' not in sys.argv:sys.argv.append('--nanbeige')
    print('离线练习模式 · 本机模型与本机资料 · 外部模型已禁用',flush=True)
    bridge.install(key)

if __name__=='__main__':
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--model',choices=list(bridge.PROFILES))
    opts,rest=parser.parse_known_args()
    sys.argv=sys.argv[:1]+rest
    try:install(opts.model)
    except ValueError as err:raise SystemExit(str(err))
    print('当前模型',bridge.MODEL,flush=True)
    app.main()
