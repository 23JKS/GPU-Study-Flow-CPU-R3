"""CPU embedding client. Index construction is intentionally outside this distribution."""
import http.client
import json
import os
import secrets
import socket
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import llama_host

ROOT = Path(__file__).resolve().parents[2]
EMB_MODEL = ROOT / "models/embeddings/Qwen3-Embedding-0.6B-Q8_0.gguf"
HOST = "127.0.0.1"

class EmbeddingServer:
    def __init__(self, use_gpu=False):
        self.use_gpu = use_gpu
        self.token = secrets.token_hex(16)
        self.port = 0
        self.proc = None
        self.devnull = None

    def start(self):
        if not EMB_MODEL.is_file():
            raise FileNotFoundError(f"Embedding model missing: {EMB_MODEL}")
        exe = ROOT / "models/runtime/llama-server.exe"
        with socket.socket() as s:
            s.bind((HOST, 0))
            self.port = s.getsockname()[1]
        cwd, model_path = llama_host.model_location(exe, EMB_MODEL)
        cmd = [
            str(exe),
            "--host", HOST,
            "--port", str(self.port),
            "--api-key", self.token,
            "--no-webui", "--offline",
            "-m", model_path,
            "--embedding",
            "--pooling", "last",
            "-c", "4096",
            "-b", "4096",
            "-ub", "4096",
            "-np", "1",
        ]
        threads, batch = llama_host.cpu_threads(limit=8)
        cmd += ["-ngl", "0", "-t", str(threads), "-tb", str(batch)]
        self.devnull = open(os.devnull, "wb")
        env = os.environ.copy()
        env.setdefault("LLAMA_ARG_CACHE_RAM", "0")
        if sys.platform.startswith("linux"):
            ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{exe.parent}:{ld}" if ld else str(exe.parent)
        popen_kw = dict(stdin=subprocess.DEVNULL, stdout=self.devnull, stderr=self.devnull, cwd=cwd, env=env)
        if sys.platform == "win32":
            popen_kw["creationflags"] = 0x08000000
        self.proc = subprocess.Popen(cmd, **popen_kw)
        for _ in range(300):
            if self.proc.poll() is not None:
                raise RuntimeError("Embedding llama-server exited unexpectedly.")
            try:
                self._req("GET", "/health", timeout=1)
                return
            except Exception:
                time.sleep(0.2)
        raise RuntimeError("Embedding server startup timed out.")

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None
        if self.devnull:
            self.devnull.close()
            self.devnull = None

    def _req(self, method, path, data=None, timeout=180):
        h = http.client.HTTPConnection(HOST, self.port, timeout=timeout)
        try:
            headers = {"Content-Type": "application/json", "Authorization": "Bearer " + self.token}
            body = json.dumps(data, ensure_ascii=False).encode("utf8") if data is not None else None
            h.request(method, path, body, headers)
            r = h.getresponse()
            raw = r.read(16 * 1024 * 1024)
            if r.status != 200:
                raise RuntimeError(f"Embedding HTTP {r.status}: {raw[:240]}")
            return json.loads(raw)
        finally:
            h.close()

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        res = self._req("POST", "/v1/embeddings", {"input": texts}, timeout=180)
        data = sorted(res["data"], key=lambda x: x["index"])
        arr = np.asarray([d["embedding"] for d in data], dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return arr / norms
