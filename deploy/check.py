"""Check the portable runtime and available GGUFs locally, without any download."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check():
    files = json.loads((ROOT/'deploy/manifests/runtime-files.json').read_text('utf8'))
    files={('knowledge/'+Path(n).name if n.startswith(('data/','workbench/enhanced/')) else n):h for n,h in files.items()}
    errors = [f for f,h in files.items() if not (ROOT/f).is_file() or sha(ROOT/f)!=h]
    if errors:
        raise SystemExit(f'运行库或索引校验失败。请关闭服务，再运行 Setup.cmd。首个异常文件为 {errors[0]}')
    print(f'运行库和检索索引已校验，共 {len(files)} 个文件。')
    present = []
    for tag in ('embedding','v4','qwen','v7'):
        manifest = json.loads((ROOT/'deploy/manifests'/f'{tag}-parts.json').read_text('utf8'))
        directory = 'models/embeddings' if tag=='embedding' else 'models'
        f = ROOT/directory/manifest['name']
        if tag!='embedding' and not f.exists():
            print(f'未安装 {f.name}')
            continue
        if not f.is_file() or f.stat().st_size!=manifest['size'] or sha(f)!=manifest['sha256']:
            raise SystemExit(f'{f.name} 未就绪。请用 Setup.cmd 重新检查。')
        present.append(tag)
        print(f'校验通过 {f.name}')
    if not {'v4','v7','qwen'}.intersection(present):
        raise SystemExit('还需安装至少一个生成模型。')
    import start, cpu_engine
    start.install()
    if not start.capabilities()['offline']:
        raise SystemExit('未启用离线模式。')
    for name in present:
        if name!='embedding':
            cpu_engine.install(name)
            import nanbeige_agent
            assert nanbeige_agent.lookup.__module__==('router_v4' if name in ('v4','v7') else 'router_qwen')
    print('路由验证通过。双击 Start-CPU.cmd 即可开始。')

if __name__=='__main__':
    check()
