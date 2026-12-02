"""語音對話。預設免按鍵：直接說話，說完停一下就會回答；朗讀中按 Enter 可打斷。Ctrl+C 離開。
用法：.venv-rag/bin/python voice/chat.py [--ptt] [--county 臺北市] [--level 國小] [--voice Meijia] [--device 1]
--ptt：改回按 Enter 開始、再按 Enter 結束的錄音方式（吵雜環境用）。
手臂尚未連接：動作指令只會寫進 voice/commands.log。
"""
import argparse, json, re, select, subprocess, sys, time, warnings
from datetime import datetime
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "rag"), str(ROOT / "voice")]
import numpy as np
import asr, commands


class Speaker:
    def __init__(self, voice):
        self.voice, self.p = voice, None

    def say(self, text):
        """逐句朗讀；使用者按 Enter 就停，回傳 False。"""
        print("🔊 " + text, flush=True)
        self.p = subprocess.Popen(["say", "-v", self.voice, text])
        while self.p.poll() is None:
            if sys.stdin.isatty() and select.select([sys.stdin], [], [], 0.05)[0]:
                sys.stdin.readline(); self.stop(); return False
            time.sleep(0.02)
        return True

    def stop(self):
        if self.p and self.p.poll() is None:
            self.p.kill()


def record(device=None):
    import sounddevice as sd
    buf = []
    with sd.InputStream(samplerate=16000, channels=1, dtype="float32", device=device, callback=lambda d, *_: buf.append(d.copy())):
        print("● 錄音中，說完按 Enter", flush=True); sys.stdin.readline()
    return np.concatenate(buf)[:, 0] if buf else np.zeros(0, "float32")


def county_only(text, cty):
    """回答「哪個縣市」時，句子除了縣市名只剩語助詞；否則當成新問題。"""
    from engine import norm, ALIAS
    t = norm(text)
    for a in sorted([cty] + [a for a, c in ALIAS.items() if c == cty] + [cty[:2]], key=len, reverse=True):
        t = t.replace(a, "")
    return not re.sub(r"[\W_]|我|是|在|住|的|啦|喔|哦|啊|吧|呀|市|縣|嗯|那|就", "", t)


class Assistant:
    def __init__(self, rag, say, county=None, level="國高中", log=ROOT / "voice/commands.log"):
        self.rag, self.say, self.county, self.level, self.log = rag, say, county, level, log
        self.pending = self.ask_q = self.guess = None

    def send(self, c):
        assert commands.valid(c), c
        with open(self.log, "a") as f:  # 日後在這裡接手臂轉接層 execute()/stop()
            f.write(json.dumps(dict(c, time=datetime.now().isoformat(timespec="seconds")), ensure_ascii=False) + "\n")

    def handle(self, text):
        """回傳 (類別, 回覆)。急停最優先，且不經 LLM。"""
        if commands.is_stop(text):
            self.pending = self.ask_q = self.guess = None
            self.send({"intent": "stop", "needs_confirmation": False, "text": text})
            self.say("已停止。"); return "stop", "已停止。"
        if self.pending:
            c, self.pending = self.pending, None
            if commands.confirmed(text):
                self.send(c); r = "收到。手臂還沒有連接，我先把指令記下來。"
                self.say(r); return "command_sent", r
            c2 = commands.parse(text)
            if c2["intent"] == "none":
                self.say("好，先不動作。"); return "cancelled", "好，先不動作。"
        if commands.confirmed(text) and not self.guess:  # 沒有待確認的事，單獨一句「對／好」不拿去問答
            r = "目前沒有要確認的事。你可以問我環保問題，或叫我撿寶特瓶。"; self.say(r); return "idle", r
        if commands.declined(text):
            self.say("好，我不會動。"); return "declined", "好，我不會動。"
        c = commands.parse(text)
        if c["intent"] == "unsupported":
            r = "我現在只會撿寶特瓶，其他東西不能動。"; self.say(r); return "unsupported", r
        if c["intent"] != "none":
            if not c["needs_confirmation"]:
                self.send(c); r = "收到。手臂還沒有連接，我先把指令記下來。"
            else:
                self.pending = c
                n = {"all": "全部的"}.get(c.get("quantity"), "%s個" % str(c.get("quantity")).replace("2", "兩"))
                r = {"pick_and_place": "我要撿起%s寶特瓶，放到塑膠回收桶，對嗎？" % n, "go_home": "我要把手臂移回原位，對嗎？", "resume": "我要繼續剛才的動作，對嗎？"}[c["intent"]]
            self.say(r); return "command", r
        tn = commands.normalize(text)
        if re.search(r"(撿|夾)", tn) and re.search(commands.OBJ, tn) and not re.search(r"回收|丟|分類|類|處理|桶|垃圾|廚餘", tn):
            # 講「撿瓶子」這件事、但不是指令也不是問分類：資料庫只有回收規定，送去問答只會答非所問
            r = "我能幫忙撿寶特瓶，要我撿請說「去撿寶特瓶」。撿寶特瓶的其他問題，我的資料沒有寫到。"
            self.say(r); return "about_robot", r
        q = text
        if self.guess:  # 上一輪問過「你是說○○嗎？」
            (cty, rest), self.guess = self.guess, None
            if commands.confirmed(text):
                q = cty + "的" + rest
            elif re.fullmatch(r"(不是|不對|不|錯了?)[。！]?", text.strip()):
                self.say("好，請再說一次，先說縣市名稱。"); return "ask_county", ""
        elif not self.ask_q:
            cs, rest = self.rag.guess_county(text)
            if len(cs) == 1:
                self.guess = (cs[0], rest); r = "你是說%s嗎？" % cs[0]
                self.say(r); return "confirm_county", r
            if cs:
                self.ask_q = rest; r = "你是說%s？" % "、".join(cs[:3])
                self.say(r); return "ask_county", r
        if self.ask_q:  # 上一輪反問過縣市
            from engine import find_county
            cty = find_county(text)[0]
            if cty and county_only(text, cty):
                q = cty + self.ask_q
            self.ask_q = None
        out, last = [], None
        from engine import find_county
        heard = find_county(q)[0]  # 地名容易聽錯，先報出來讓人能發現
        for t, last in self.rag.stream(q, self.county, self.level):
            if not out and heard and last.kind == "answer":
                t = "你問的是%s。" % heard + t
            out.append(t)
            if self.say(t) is False:
                break
        if last.kind == "ask_county":
            self.ask_q = q
        if last.kind == "answer":
            ag = list(dict.fromkeys(d["agency"] for d in last.sources))[:2]
            for d in last.sources:
                print("   來源：%s／%s%s" % (d["agency"], d["title"], "（待核對）" if d["needs_review"] else ""))
            self.say("資料來源是%s。%s" % ("和".join(ag), "".join(last.notes)))
        return last.kind, "".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--county"); ap.add_argument("--level", default="國高中", choices=["國小", "國高中", "大專"])
    ap.add_argument("--voice", default="Meijia"); ap.add_argument("--ptt", action="store_true"); ap.add_argument("--device", type=int)
    a = ap.parse_args()
    from engine import Rag
    print("載入模型…", flush=True)
    sp = Speaker(a.voice); bot = Assistant(Rag(), sp.say, a.county, a.level)
    asr.transcribe(np.random.default_rng(0).normal(0, .02, 16000).astype("float32"))
    if a.ptt:
        print("準備好了。按 Enter 開始說話，Ctrl+C 離開。錄音不存檔。")
    try:
        if a.ptt:
            while True:
                print("> ", end="", flush=True); sys.stdin.readline()
                t = asr.transcribe(record(a.device))
                if not t:
                    print("沒聽到聲音，請再說一次。"); continue
                print("🎤 " + t); bot.handle(t)
        from listen import Listener
        mic = Listener(a.device)
        sp.say("我準備好了，請說。"); mic.flush()
        print("（直接說話；說完停一下就會回答。朗讀中按 Enter 打斷，Ctrl+C 離開。錄音不存檔。）")
        while True:
            print("👂 聆聽中…", flush=True)
            audio = mic.next(on_start=lambda: print("● 收音中", flush=True))
            t = asr.transcribe(audio)
            if not t:
                print("（沒聽清楚，略過）"); mic.flush(); continue
            print("🎤 " + t); bot.handle(t); mic.flush()
    except KeyboardInterrupt:
        sp.stop(); print("\n結束。")
