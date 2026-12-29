"""Per-request events shared by both local backends. cpu_engine.install binds lookup and solve."""
import nanbeige

def record(job, name, label, summary, ok=True):
    event = dict(name=name, label=label, summary=summary[:450], ok=ok)
    job.tool_log.append(event)
    job.emit("tool", **event)


def snippets(items):
    return "\n".join(f"[{i['id']}] {i['title']}\n{i['body']}" for i in items)


def plain(job, system, prompt):
    return nanbeige.generate(job, [
        dict(role="system", content=system), dict(role="user", content=nanbeige.clean(prompt))
    ])
