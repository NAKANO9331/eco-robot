"""作答模型：Google 官方 Gemma 4 E4B（QAT Q4_0 GGUF），用 llama.cpp 官方 Windows 版 llama-server 在本機執行。

- 模型：google/gemma-4-E4B-it-qat-q4_0-gguf（Google DeepMind 發布，Apache-2.0）。
- 執行：ggml-org/llama.cpp 的 llama-server.exe（放在 local/third_party/llama.cpp/，或用環境變數 ECO_LLAMA_SERVER 指定）。
- 程式只用標準函式庫的 HTTP 呼叫 /v1/chat/completions；溫度 0（貪婪解碼），關閉思考模式。
伺服器若已在 ECO_LLM_PORT（預設 8089）執行就直接用；否則由這裡啟動，程式結束時關掉。
"""
import atexit
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from eco_robot.paths import ROOT, THIRD_PARTY

REPO, REV, FILE = "google/gemma-4-E4B-it-qat-q4_0-gguf", "4b4a2c1d584be7264f87aac328a1bc739ce81b6c", "gemma-4-E4B_q4_0-it.gguf"
SERVER = Path(os.environ.get("ECO_LLAMA_SERVER", THIRD_PARTY / "llama.cpp/llama-server.exe"))
PORT = int(os.environ.get("ECO_LLM_PORT", "8089"))
LOG = ROOT / "out/llama-server.log"


class LLM:
    def __init__(self, ctx=4096, gpu_layers=None):
        """gpu_layers：放到顯示卡的層數；None 交給 llama.cpp 自動決定（依剩餘顯示記憶體）。"""
        self.url, self.proc = "http://127.0.0.1:%d" % PORT, None
        if self._alive():
            return
        if not SERVER.exists():
            raise SystemExit("找不到 %s。請照 README「安裝」下載 llama.cpp Windows 版並解壓到 local/third_party/llama.cpp/。" % SERVER)
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(REPO, FILE, revision=REV)
        args = [str(SERVER), "-m", path, "--host", "127.0.0.1", "--port", str(PORT), "-c", str(ctx), "--jinja", "-np", "1"]
        if gpu_layers is not None:
            args += ["-ngl", str(gpu_layers)]
        LOG.parent.mkdir(exist_ok=True)
        self._log = open(LOG, "w", encoding="utf-8", errors="replace")
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        self.proc = subprocess.Popen(args, stdout=self._log, stderr=subprocess.STDOUT, creationflags=flags)
        atexit.register(self.close)
        t = time.time()
        while not self._alive():
            if self.proc.poll() is not None or time.time() - t > 300:
                self.close()
                tail = LOG.read_text(encoding="utf-8", errors="replace")[-1500:]
                raise SystemExit("llama-server 啟動失敗，紀錄在 %s：\n%s" % (LOG, tail))
            time.sleep(0.5)

    def _alive(self):
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                return r.status == 200
        except (urllib.error.URLError, OSError):
            return False

    def _req(self, messages, max_tokens, stream):
        body = dict(messages=messages, max_tokens=max_tokens, temperature=0.0, top_k=1, stream=stream,
                    chat_template_kwargs={"enable_thinking": False})
        req = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=300)

    def generate(self, messages, max_tokens):
        with self._req(messages, max_tokens, False) as r:
            return json.loads(r.read())["choices"][0]["message"].get("content") or ""

    def stream(self, messages, max_tokens):
        """逐段產生文字。"""
        with self._req(messages, max_tokens, True) as r:
            for line in r:
                line = line.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    return
                piece = json.loads(data)["choices"][0].get("delta", {}).get("content")
                if piece:
                    yield piece

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
