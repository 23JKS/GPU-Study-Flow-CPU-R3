"""Local-only single slot. No telemetry, cloud endpoints, or persisted questions."""
from pathlib import Path
import gc, shutil, socket, tempfile, threading, time
import nanbeige
import exercise_templates as et
import rag, search, course_index

ROOT = Path(__file__).resolve().parents[2]
cache = tempfile.TemporaryDirectory(prefix="gpu-flow-")
info = {}

def init():
    if info:
        return info
    scratch=Path(cache.name)
    # The procedure loader may save a cache. Keep it outside the repository.
    shutil.copyfile(rag.DATA_DIR / "procedure_index.npz",scratch / "procedure_index.npz")
    methods=course_index.initialize(scratch)
    info.update(records=len(rag._ids),methods=methods,dense=bool(rag._ready),
                backend="cpu",context=4096,version="GPU Flow 1")
    return info

def close():
    nanbeige.close()
    rag.close()
    gc.collect()

class Stopped(Exception):
    pass


class Job:
    def __init__(self, send):
        self.send = send
        self.cancelled = threading.Event()
        self.stream_socket = None
        self.stop_provider = None
        self.used_local_model = False
        self.started = time.monotonic()
        self.pause = threading.Event()
        self.manual = False
        self.after = 1
        self.step = 0

    def control(self, action):
        if action == "pause":
            self.pause.set()
            self._disconnect()
        elif action in ("next", "all"):
            self.manual = action == "next"
            self.pause.clear()
        else:
            raise ValueError("未知流程操作")

    def checkpoint(self, step, note, **fields):
        # A manual stop is armed before publishing the snapshot. Resume cannot be lost.
        self.step = step
        if self.manual and self.after <= step < 8:
            self.pause.set()
        self.send(dict(event="snapshot", step=step, note=note, fields=fields))
        self.check()

    def cancel(self):
        self.cancelled.set()
        self._disconnect()

    def _disconnect(self):
        stop = self.stop_provider
        if stop:
            stop()
        sock = self.stream_socket
        if sock:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def check(self):
        if self.cancelled.is_set():
            raise Stopped

        if self.pause.is_set():
            self.send(dict(event="paused", step=self.step))
            last = time.monotonic()
            while self.pause.is_set():
                if self.cancelled.wait(0.08):
                    raise Stopped
                if time.monotonic() - last > 4:
                    self.send(dict(event="ping"))
                    last = time.monotonic()
            if self.cancelled.is_set():
                raise Stopped
            self.send(dict(event="resumed", step=self.step))

    def emit(self, event, **data):
        self.check()
        self.send(dict(event=event, **data))

    def phase(self, index, detail):
        self.step = index
        self.emit("stage", step=index, detail=detail)
