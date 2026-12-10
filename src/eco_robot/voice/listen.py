"""免按鍵收音：用音量自動判斷「開始說話」與「說完了」（不需額外模型）。
Segmenter 只做判斷、不碰麥克風，方便用錄音檔測試；Listener 接麥克風。"""
import queue
import time

import numpy as np

SR, FRAME = 16000, 480  # 30 ms


class Segmenter:
    def __init__(self, start_ms=120, end_ms=800, pre_ms=600, min_ms=250, max_s=12.0):
        f = lambda ms: max(1, int(ms / 30))
        self.start_n, self.end_n, self.pre_n, self.min_n, self.max_n = f(start_ms), f(end_ms), f(pre_ms), f(min_ms), int(max_s * 1000 / 30)
        self.hist = []  # 沒人說話時最近約 3 秒的音量，用來估環境噪音
        self.reset()

    def reset(self):
        self.pre, self.buf, self.loud, self.quiet, self.on, self.recent = [], [], 0, 0, False, []

    @property
    def floor(self):
        return float(np.percentile(self.hist, 20)) if self.hist else 0.003

    def feed(self, frame):
        """每次餵 30 ms；句子結束時回傳整句音訊，否則回傳 None。"""
        self.recent = (self.recent + [float(np.sqrt(np.mean(frame ** 2)))])[-3:]
        e = sum(self.recent) / len(self.recent)  # 平滑 90 ms，避免字間短暫變小就斷句
        hi, lo = max(self.floor * 2.2, 0.006), max(self.floor * 1.6, 0.004)
        if not self.on:
            self.pre = (self.pre + [frame])[-self.pre_n:]
            self.hist = (self.hist + [e])[-100:]
            self.loud = self.loud + 1 if e > hi else 0
            if self.loud >= self.start_n:
                self.on, self.buf, self.quiet, self.lead = True, list(self.pre), 0, len(self.pre)
            return None
        self.buf.append(frame)
        self.quiet = self.quiet + 1 if e < lo else 0
        if self.quiet >= self.end_n or len(self.buf) >= self.max_n:
            speech = len(self.buf) - self.quiet - self.lead + self.start_n  # 不算開頭保留的那段
            out = np.concatenate(self.buf); self.reset()
            return out if speech >= self.min_n else None
        return None

    @property
    def speaking(self):
        return self.on


class Listener:
    def __init__(self, device=None):
        import sounddevice as sd
        self.q, self.seg = queue.Queue(), Segmenter()
        self.st = sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=FRAME, device=device,
                                 callback=lambda d, *_: self.q.put(d[:, 0].copy()))
        self.st.start()

    def flush(self):
        """朗讀完後丟掉這段時間收到的聲音（避免把自己的朗讀當成問題）。"""
        time.sleep(0.25)
        while not self.q.empty():
            self.q.get_nowait()
        self.seg.reset()

    def next(self, on_start=None, idle=None):
        """回傳一句話的音訊。idle()：沒人在說話時若回傳 True，就先回傳 None（讓主程式插播手臂消息）。"""
        while True:
            if idle and not self.seg.speaking and idle():
                return None
            was = self.seg.speaking
            out = self.seg.feed(self.q.get())
            if on_start and not was and self.seg.speaking:
                on_start()
            if out is not None:
                return out

    def close(self):
        self.st.stop(); self.st.close()
