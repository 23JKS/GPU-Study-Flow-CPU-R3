"""Single local provider. The engine selects one of the two CPU model profiles."""
import nanbeige

NAMES = {"nanbeige": nanbeige.NAME, "local": "本机工具"}

class Chain:
    def __init__(self, job, first):
        if first not in NAMES:
            raise ValueError("不支持外部模型。")
        self.job = job
        self.last = "nanbeige"
        self.queue = []
        self.history = []
