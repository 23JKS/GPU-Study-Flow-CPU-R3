"""Opt-in local profile for Nanbeige course-v4. No solution keys or network calls."""

from functools import lru_cache
import json
import re
import unicodedata
import nanbeige


def canon(s):
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]", "", unicodedata.normalize("NFKC", s).lower())


@lru_cache(maxsize=1)
def allowed():
    # Index IDs were screened against the original questions before training.
    ids = json.loads((nanbeige.ROOT / "v2-data" / "allowed-ids.json").read_text("utf8"))
    return frozenset(k.split(":", 1)[1] for k in ids if k.startswith(("db:", "ref:")))


def safe_source(key, row, original):
    if key not in allowed() or row.get("kind") not in ("课件", "考点", "参考书"):
        return False
    if row.get("warn"):
        return False
    body = canon(
        str(row.get("title", ""))
        + " "
        + str(row.get("body", ""))
        + " "
        + str(row.get("study_note", ""))
    )
    q = canon(re.sub(r"^【[^】]*】", "", original))
    return not q or len(q) < 16 or q not in body


def checked_tools(d):
    """Use the same local course checks as the other Study Flow providers."""
    import course_checks
    import course_facts
    import cuda_cards
    import cann_reason
    from local_runtime import cache
    import procedure_solver as ps

    q = d["q"]
    shared = d["shared"]
    parsed = d["p"]
    hints = []
    if parsed:
        record = course_checks.solve(parsed, shared)
        if record and record.get("pick"):
            return (record["pick"], record["answer"], "课程规则"), hints
        if parsed["multiple"]:
            ev = course_facts.evidence(d["stem"], shared)
            if ev:
                hints.append(ev["proof"])
            facts = ps.build_multichoice_evidence(q)
            if facts:
                hints.append(facts)
        elif not shared and not parsed["selectFalse"]:

            def select(system, user, schema, limit):
                # No guessed numeric arguments. Derive only unambiguous source references.
                for opt in schema["oneOf"][:-1]:
                    columns = opt["properties"]
                    goal = columns["所求"]["enum"][0]
                    card = ps.PROC_BY_GOAL[goal]
                    if not ps.target_applicable(card, d["stem"]):
                        continue
                    form = {"所求": goal}
                    for slot in card.slots:
                        values = [x for x in columns[slot]["enum"] if x != "?"]
                        if len(values) != 1:
                            break
                        form[slot] = values[0]
                    else:
                        return json.dumps(form), 0
                return json.dumps({"所求": ps.UNKNOWN_GOAL}), 0

            from pathlib import Path

            result = ps.solve_with_procedures(q, Path(cache.name), select)
            if result["status"] == "adopted":
                return (result["pick"], result["trace"], "流程卡验算"), hints
    else:
        ev = ps.build_cann_open_evidence(q)
        if ev:
            hints.append(ev)
    for mod, label in [(cann_reason, "Ascend C 验算"), (cuda_cards, "CUDA 代码验算")]:
        if mod.enabled(q, shared):
            facts, letter = mod.analyze(q, shared)
            if parsed and letter:
                return (letter, "\n".join(facts), label), hints
            if facts:
                hints.append("\n".join(facts))
    return None, [str(x)[:450] for x in hints if x]


def request(d, context, calls, checked=None):
    q = d["q"]
    if d["p"]:
        instruction = "只输出正确选项的大写字母，多个字母按顺序连写。"
        if d["p"]["multiple"]:
            instruction += "逐项判断，不要漏选或多选。"
    elif q.lstrip().startswith("【填空】"):
        instruction = "只填写所缺内容，数值按题设单位，函数名区分大小写。"
    else:
        instruction = "请按题目要求直接作答，注意单位、下标和边界条件。"
        if "①" in q and "②" in q:
            instruction += "按空格编号依次作答，每个编号只给一次，区分大小写，不复述题干。"
        elif q.lstrip().startswith("【大题】"):
            instruction += "逐项列出简短计算或所需程序代码，各小问均作答。"
    tooltext = "\n".join(str(m["content"]) for m in calls if m["role"] == "tool")
    if checked:
        tooltext += "\n" + checked["proof"]
    parts = [instruction, "资料只供参考，题设优先。不要发起新工具请求。"]
    if context:
        parts += ["参考资料", context]
    if tooltext:
        parts += ["工具记录", tooltext]
    if d["shared"]:
        parts += ["公共材料", d["shared"]]
    parts += ["题目", q]
    return [dict(role="user", content=nanbeige.clean("\n".join(parts)))]
