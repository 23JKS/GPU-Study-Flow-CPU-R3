"""Free-form offline Q&A. History is supplied by the current page, not persisted."""
import adaptive_decode
import cpu_engine as cpu
import flow

MAX_TURNS = 16

def context(data, job):
    question = data.get("q")
    shared = data.get("shared", "")
    previous = data.get("continue", "")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("请输入要问模型的问题。")
    if not isinstance(shared, str) or not isinstance(previous, str):
        raise ValueError("问题、公共材料和已有回答必须是文本。")
    if len(question) + len(shared) > 24000:
        raise ValueError("问题与公共材料合计不能超过 24,000 个字符。")
    history = data.get("history", [])
    if not isinstance(history, list) or len(history) > MAX_TURNS:
        raise ValueError("对话记录格式错误或过长。")
    turns = []
    for turn in history:
        if not isinstance(turn, dict) or set(turn) != {"q", "reply"} or not all(
            isinstance(s, str) and s.strip() and len(s) <= 24000 for s in turn.values()
        ):
            raise ValueError("对话记录须由完整的问题与回答组成。")
        turns.extend([dict(role="user", content=turn["q"]),
                      dict(role="assistant", content=turn["reply"])])
    body = question.strip()
    if shared.strip():
        body = "用户提供的参考材料\n" + shared.strip() + "\n\n问题\n" + body
    system = dict(role="system", content="结合对话上下文直接回答当前问题。默认使用中文，遵守用户指定的语言和格式。")
    current = [dict(role="user", content=body)]
    if previous:
        current += [
            dict(role="assistant", content=previous[-2400:]),
            dict(role="user", content="请从上次中断的位置接着回答，避免重复前文。"),
        ]
    cpu.boot(job)

    def fit(n):
        job.check()
        messages = [system] + (turns[-2*n:] if n else []) + current
        tokens = adaptive_decode.count(cpu, cpu.prompt_text(messages))
        return messages, cpu.CONTEXT - tokens - 16

    messages, available = fit(0)
    if available < 64:
        raise ValueError("当前问题或公共材料过长，请缩短输入。")
    # Take the longest suffix of complete exchanges that leaves room for an
    # answer. Tokenization is local and does not perform a second generation.
    keep, high = 0, len(history)
    while keep < high:
        n = (keep + high + 1) // 2
        candidate, room = fit(n)
        if room >= 512:
            messages, available, keep = candidate, room, n
        else:
            high = n - 1
    return messages, min(1024, available), keep


def answer(data, job):
    messages, job.cpu_cap, keep = context(data, job)
    job.emit("chat_context", turns=keep)
    job.stream_answer = True
    try:
        text, status = cpu.generate(job, messages)
    finally:
        job.stream_answer = False
    previous = data.get("continue", "")
    if not text:
        return flow.outcome("", previous or "模型未返回内容，请检查输入。", "直接问答", status="review")
    return flow.outcome("", previous + text, "直接问答", status=status)
