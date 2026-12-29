"""Initialize only the selected course references, local calculator notes and procedure cards."""
import functools
from pathlib import Path
import re
import course_notes, exercise_templates, procedure_rag, search, rag

def initialize(folder):
    original_init=search.init
    parse=search.parse
    def protected(text):
        return parse(procedure_rag.protect_math_text(text))

    @functools.lru_cache(256)
    def find_with_rag(q, kind="", c=0):
        hits = rag.hybrid_find(q, kind=kind, c=c)
        if not c and kind in ("", "考点"):
            parsed = search.parse(q)
            stem = parsed["stem"] if parsed else q
            card = exercise_templates.match(stem)
            ids = ([card["id"]] if card else []) + [f"gpu-note-{i}" for i in course_notes.matching(stem)]
            notes = [k for k in ids if k in search.records]
            if notes:
                return notes + list(hits)
        return hits


    search.parse=protected
    search.find=find_with_rag
    rag._lex_find.cache_clear()
    original_init(rag.DATA_DIR / 'knowledge.sqlite3')
    if not rag.init(use_gpu_emb=False):
        raise RuntimeError('课程检索索引缺失，请在仓库目录更新代码和知识库。')
    for i in range(len(course_notes.CARDS)):
        note=course_notes.record(i)
        search.records[note['id']]=note
    exercise_templates.records.cache_clear()
    search.records.update(exercise_templates.records())
    procedures=procedure_rag.get_index(folder,embed_fn=rag._embed_query)
    return len(procedures.cards)
