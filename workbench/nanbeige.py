"""Compatibility slot populated by cpu_engine.install. No GPU or network fallback."""
V4 = True
NAME = 'CPU R3'
ADAPTER_PATH = ''

def installed():return False
def loaded():return False
def close():pass
def generate(*args, **kwargs):
    raise RuntimeError('请使用 Start-CPU.cmd 启动本机 CPU 工作台。')

def clean(text):
    # Input and retrieved text must not introduce a new turn or a tool message.
    for tag in ("<|", "<think>", "</think>", "<tool_call>", "</tool_call>",
                "<tool_response>", "</tool_response>"):
        text = text.replace(tag, tag.replace("<", "〈"))
    return text


