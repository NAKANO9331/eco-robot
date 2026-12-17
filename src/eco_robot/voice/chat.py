r"""語音對話。預設免按鍵：直接說話，說完停一下就會回答；朗讀中按 Enter 可打斷。Ctrl+C 離開。
用法：python -m eco_robot.voice.chat（或 start.bat、eco-robot） [--ptt | --text] [--arm sim|photos|dry|real] [--county 臺北市] [--level 國小] [--voice Hanhan] [--device 1]
--ptt：改回按 Enter 開始、再按 Enter 結束的錄音方式（吵雜環境用）。
--text：打字代替說話，機器人照樣出聲回答（沒有麥克風時測試用）。
--arm：接上分類手臂（eco_robot/voice/arm_link.py）。sim＝假桌面、只印 G-code；photos＝實拍照片跑辨識、只印 G-code；
       dry＝Hand-eye 實機的 D405 相機偵測、手臂只印指令；real＝實際上機（WLKATA Mirobot）。沒給就不接手臂，指令只寫進 out/commands.log。
--arm-detector block|yolo|color：相機辨識頂面貼回收物圖片的積木（預設，參考圖見 eco_robot/vision/blocks.py）、
       垃圾分類模型，或 Hand-eye 的顏色積木（紅＝塑膠、綠＝紙、藍＝金屬，見 config/handeye.json）。
"""
import argparse
import json
import logging
import os
import re
import sys
import warnings

from eco_robot.paths import ROOT

# 模型早已在本機：關掉進度條和雜訊（那些「Fetching / Download complete 0.00B」只是讀快取，沒有在下載）
for k, v in (("HF_HUB_OFFLINE", "1"), ("HF_HUB_DISABLE_PROGRESS_BARS", "1"), ("TRANSFORMERS_VERBOSITY", "error"), ("TOKENIZERS_PARALLELISM", "false")):
    os.environ.setdefault(k, v)
logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)
from datetime import datetime

warnings.filterwarnings("ignore")
import numpy as np

from eco_robot.voice import asr, commands, overview, smalltalk
from eco_robot.voice.tts import Speaker


def record(device=None):
    import sounddevice as sd
    buf = []
    with sd.InputStream(samplerate=16000, channels=1, dtype="float32", device=device, callback=lambda d, *_: buf.append(d.copy())):
        print("（錄音中，說完按 Enter）", flush=True); sys.stdin.readline()
    return np.concatenate(buf)[:, 0] if buf else np.zeros(0, "float32")


# 語音模式的顯示記憶體分配（RTX 3050 Ti 4 GB 實測，2026-12-08）：辨識、向量、重排序放顯示卡，作答模型全放 CPU（-ngl 0）。
# 三者同放顯示卡會超出 4 GB、Windows 改用共用記憶體，辨識和檢索都變慢：首句中位 9.05 秒 → 3.55 秒。
# 文字模式沒有辨識，作答模型由 llama.cpp 自動放顯示卡（較快）。
VOICE_LLM_GPU_LAYERS = 0


def load_voice_rag():
    """先載辨識，再載問答（作答模型放 CPU）。"""
    from eco_robot.rag import engine
    asr.load()
    engine.CONF["llm_gpu_layers"] = VOICE_LLM_GPU_LAYERS
    return engine.Rag()


def county_only(text, cty):
    """回答「哪個縣市」時，句子除了縣市名只剩語助詞；否則當成新問題。"""
    from eco_robot.rag.engine import ALIAS, norm
    t = norm(text)
    for a in sorted([cty] + [a for a, c in ALIAS.items() if c == cty] + [cty[:2]], key=len, reverse=True):
        t = t.replace(a, "")
    return not re.sub(r"[\W_]|現在|目前|我們|我|是|在|住|的|啦|喔|哦|啊|吧|呀|市|縣|嗯|那|就", "", t)


QUESTION = re.compile(r"嗎|呢|怎|如何|哪|什麼|甚麼|為什麼|多少|幾|是否|有沒有|可不可以|能不能|要不要|是不是|[?？]")
CANCEL = re.compile(r"(不|不要|不用|不對|不是|錯了?|取消|算了|先不要|等一下|等等|沒有|別|不用了|不要了)+(啦|了|喔|啊|吧)?")


def split_questions(text):
    """「寶特瓶是塑膠回收嗎？鏡子是回收嗎？」→ 兩題。每段都要像問句且夠長才拆，否則原樣。"""
    parts = [p.strip() for p in re.split(r"(?<=[?？])|(?<=嗎)[，,。\s]+", text) if p.strip(" ，,。")]
    parts = [p.strip(" ，,。") for p in parts]
    if len(parts) > 1 and all(len(re.sub(r"[\W_]", "", p)) >= 4 and QUESTION.search(p) for p in parts):
        return parts
    return [text]


SEP = r"[、，,]|還有|以及|跟|和|及"
QTY = r"^(還有|另外)?(一些|一點|[一二兩三四五六七八九十幾\d]+(個|面|袋|包|支|瓶|張|台|件|塊|顆|罐|盒|箱|堆))?"
ASK_HOW = re.compile(r"^(那)?(應該|請問)?(要|該)?(怎麼|如何)(分|分類|丟|處理|回收)(呢|啊)?$|^(要|該)?丟(哪|哪裡)(呢)?$")
OTHER_ACT = re.compile(r"(幫|替)我(把(它|這些|那些|它們))?(拿去)?(丟掉?|丟了|回收|處理|倒掉|收走)(吧|好嗎|好不好)?$")
FOLLOW = re.compile(r"這些|那些|這個|那個|它們?|這樣|那樣|同一個|^(那|可是|但是|所以|還是|那如果|如果)")
ASR_FIX = [("廚藝", "廚餘"), ("除餘", "廚餘"), ("出餘", "廚餘")]


def find_county_in(t):
    from eco_robot.rag.engine import find_county
    return find_county(t)[0]


def fix_asr(t):
    for a, b in ASR_FIX:
        t = t.replace(a, b)
    return t


def split_items(text):
    """「我想要回收鏡子、瓶子、還有一些廚餘垃圾。應該要怎麼分？」→ ["鏡子", "瓶子", "廚餘垃圾"]。
    只認一個清單句（其餘句子只能是縣市、「怎麼分」、「幫我丟掉」）；每項 2–8 字、不像問句才拆。"""
    from eco_robot.rag.engine import find_county
    rest = []
    for s in [x.strip() for x in re.split(r"[。！？?!；;]", text) if x.strip(" ，,")]:
        s = s.strip(" ，,")
        cty = find_county(s)[0]
        if (cty and county_only(s, cty)) or ASK_HOW.match(re.sub(r"[\W_]", "", s)) or OTHER_ACT.search(s):
            continue
        rest.append(s)
    if len(rest) != 1:
        return []
    s = re.sub(r"^(我|我們)?(現在)?(想要|想|要|需要|有|手上有|家裡有)?(回收|丟掉?|處理)?", "", rest[0])
    s = re.sub(r"(要|該|應該)?(怎麼|如何)(分|分類|丟|處理|回收)(呢)?$|(要)?丟(哪|哪裡)(呢)?$", "", s)
    items = [re.sub(QTY, "", x).strip() for x in re.split(SEP, s)]
    items = [x for x in items if x]
    if 2 <= len(items) <= 5 and all(2 <= len(x) <= 8 and not QUESTION.search(x) for x in items):
        return list(dict.fromkeys(items))
    return []


class Assistant:
    def __init__(self, rag, say, county=None, level="國高中", log=ROOT / "out/commands.log", arm=None):
        self.rag, self.say, self.county, self.level, self.log, self.arm = rag, say, county, level, log, arm
        self.pending = self.ask_q = self.guess = self.topic = None

    def send(self, c):
        """寫進 commands.log（留紀錄），有接手臂就送過去。回傳手臂有沒有收到。"""
        assert commands.valid(c), c
        with open(self.log, "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(c, time=datetime.now().isoformat(timespec="seconds")), ensure_ascii=False) + "\n")
        return bool(self.arm and self.arm.send(c))

    @property
    def arm_on(self):
        return bool(self.arm and self.arm.alive)

    def announce(self):
        """手臂做完（或出事）的消息：在兩輪對話之間唸出來。"""
        for t in self.arm.notices() if self.arm else []:
            self.say(t)

    def scan(self, c):
        """「看看桌上有什麼」：手臂端拍照辨識，唸出各類幾個、能撿幾個。"""
        if not self.arm_on:
            self.send(c); r = "收到。手臂還沒有連接，我先把指令記下來。"
            self.say(r); return "command", r
        self.say("我看一下桌面。")
        objs = self.arm.scan()
        if objs is None and getattr(self.arm, "last_scan_error", None) == "camera_moved":
            from eco_robot.voice.arm_link import CAMERA_MOVED
            r = CAMERA_MOVED
        elif objs is None:
            r = "我現在沒辦法看桌面，請等一下再試。"
        else:
            from eco_robot.voice.arm_link import describe_scan
            r = describe_scan(objs)
        self.say(r); return "scan", r

    def remember_county(self, text):
        """使用者講過的縣市記到整段對話結束（之後的問題沒講縣市就用它）。"""
        from eco_robot.rag.engine import find_county
        cty = find_county(text)[0]
        if cty:
            self.county = cty
        return cty

    def handle(self, text):
        """回傳 (類別, 回覆)。急停最優先，且不經 LLM。"""
        if commands.is_stop(text):
            self.pending = self.ask_q = self.guess = None
            self.send({"intent": "stop", "needs_confirmation": False, "text": text})
            self.say("已停止。"); return "stop", "已停止。"
        text = fix_asr(text)
        if self.pending:
            c, self.pending = self.pending, None
            if commands.confirmed(text):
                r = "好，開始動作。要停下來就說「停止」。" if self.send(c) else "收到。手臂還沒有連接，我先把指令記下來。"
                self.say(r); return "command_sent", r
            tn = commands.normalize(text)
            if c["intent"] == "pick_and_place" and re.search(commands.OBJ, tn) and re.search(r"\d|[一兩二三四五全]", tn) \
                    and not re.search(commands.VERB, tn) and not QUESTION.search(tn):
                text = "撿" + text  # 「我要兩個寶特瓶」：改數量，重新確認
            elif CANCEL.fullmatch(re.sub(r"[\W_]", "", tn)):
                self.say("好，先不動作。"); return "cancelled", "好，先不動作。"
            elif commands.parse(text)["intent"] == "none":
                print("（取消剛才待確認的動作）", flush=True)  # 改問別的事：不動作，直接回答新問題
        st = smalltalk.reply(text)  # 你好、再見、謝謝、幾點…：固定回覆，不送問答
        if st:
            self.guess = self.ask_q = None
            self.say(st[1]); return st
        text = smalltalk.strip_greeting(text)  # 「你好，請問…」只留問題
        from eco_robot.rag.engine import find_county
        cty = find_county(text)[0]
        if cty and county_only(text, cty) and not self.ask_q and not self.guess:  # 「我在高雄市」：記下來
            self.county = cty; self.guess = None
            r = "好，我記住你在%s。" % cty; self.say(r); return "county_set", r
        qs = split_questions(text)
        if len(qs) > 1:  # 一句問兩件事：分開查，免得模型答一半說「沒提到」整句被丟掉
            for q in qs:
                kind, r = self.handle(q)
                if kind in ("ask_county", "confirm_county", "stop"):
                    break
            return kind, r
        if commands.confirmed(text) and not self.guess:  # 沒有待確認的事，單獨一句「對／好」不拿去問答
            r = "目前沒有要確認的事。你可以問我環保問題，或叫我撿寶特瓶。"; self.say(r); return "idle", r
        if commands.declined(text):
            self.say("好，我不會動。"); return "declined", "好，我不會動。"
        c = commands.parse(text)
        if c["intent"] == "unsupported":
            r = ("%s不是我能撿的東西。" % c["item"] if c.get("item") else "這個我不能撿。") + "我只撿桌上的紙類、紙容器、塑膠、金屬和玻璃。"
            self.say(r); return "unsupported", r
        if c["intent"] != "none":
            if c["intent"] == "scan":
                return self.scan(c)
            if not c["needs_confirmation"]:
                r = ("好，先暫停。" if c["intent"] == "pause" else "收到。") if self.send(c) else "收到。手臂還沒有連接，我先把指令記下來。"
            else:
                self.pending = c
                r = commands.describe(c) if c["intent"] == "pick_and_place" else \
                    {"go_home": "我要把手臂移回原位，對嗎？", "resume": "我要繼續剛才的動作，對嗎？"}[c["intent"]]
            self.say(r); return "command", r
        tn = commands.normalize(text)
        if re.search(r"(撿|夾)", tn) and re.search(commands.OBJ, tn) and not re.search(r"回收|丟|分類|類|處理|桶|垃圾|廚餘", tn):
            # 講「撿瓶子」這件事、但不是指令也不是問分類：資料庫只有回收規定，送去問答只會答非所問
            r = "我能幫忙撿桌上的可回收物，要我撿請說「去撿寶特瓶」或「把桌上的東西分類」。這方面的其他問題，我的資料沒有寫到。"
            self.say(r); return "about_robot", r
        if overview.wanted(text):  # 「介紹一下臺北市的垃圾分類」：沒有指定物品，改做總覽
            return self.introduce(text)
        items = split_items(text)
        acting = bool(OTHER_ACT.search(re.sub(r"[。！!？?\s]+$", "", text)))
        if acting:  # 「…幫我丟掉」：手臂只撿桌上的可回收物，改成告訴他怎麼分
            self.remember_county(text)
            self.say("我只會撿桌上的可回收物，這些東西沒辦法幫你丟，我告訴你怎麼分。")
        if items:  # 一次列好幾樣：逐項查，免得一項查不到整句被丟掉
            self.remember_county(text)
            for it in items:
                kind, r = self.ask(it + "要怎麼丟？", topic=False)
                if kind in ("ask_county", "confirm_county"):
                    break
            return kind, r
        if acting:
            text = OTHER_ACT.sub("", re.sub(r"[。！!？?\s]+$", "", text)).strip(" ，,。") + "要怎麼丟？"
        return self.ask(text)

    def introduce(self, text):
        cty = self.remember_county(text) or self.county
        if self.county and not find_county_in(text):
            print("   （沿用縣市：%s）" % self.county, flush=True)
        out, docs = [], []
        for t, docs in self.overview_stream(self.rag, cty, self.level):
            if not out and (cty or "臺灣") not in t:
                t = "%s的垃圾分類大致是這樣：" % (cty or "臺灣") + t
            out.append(t)
            if self.say(t) is False:
                break
        if not out:
            r = "我的資料沒有%s的分類總覽，你可以問我某樣東西要怎麼丟。" % (cty or "全國"); self.say(r); return "refuse", r
        self.topic = "%s的垃圾分類規則" % (cty or "全國")
        src = list(dict.fromkeys((d["agency"], d["title"]) for d in docs))
        for d in src[:6]:
            print("   來源：%s／%s" % d)
        if len(src) > 6:
            print("   來源：另有 %d 筆" % (len(src) - 6))
        print("   附註：想知道某樣東西怎麼丟，可以直接問，例如「%s的電池怎麼丟」。" % (cty or ""))
        return "overview", "".join(out)

    overview_stream = staticmethod(overview.stream)

    def ask(self, text, topic=True):
        """送問答。topic：記住這題，之後的「那這些呢」「可是…」接著它問。"""
        from eco_robot.rag.engine import find_county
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
            cty = find_county(text)[0]
            if cty and county_only(text, cty):
                q = cty + self.ask_q
                self.county = cty
            self.ask_q = None
        heard = self.remember_county(q)  # 地名容易聽錯，先報出來讓人能發現
        base = q
        if topic and self.topic and FOLLOW.search(text) and len(text) <= 30:  # 追問：帶上前一題
            q = "前一題問「%s」，接著問：%s" % (self.topic, q)
            print("   （接著前一題：%s）" % self.topic, flush=True)
        if self.county and not heard:
            print("   （沿用縣市：%s）" % self.county, flush=True)
        out, last, hold = [], None, None
        for t, last in self.rag.stream(q, self.county, self.level):
            if not out and last.kind == "refuse" and self.county and "臺灣" not in t:
                hold = t; break  # 縣市資料查不到：先別說，改查全國
            if not out and heard and last.kind == "answer":
                t = "你問的是%s。" % heard + t
            out.append(t)
            if self.say(t) is False:
                break
        if hold:
            from eco_robot.rag.engine import strip_county
            print("   （%s的資料查不到，改查全國資料）" % self.county, flush=True)
            for t, last in self.rag.stream(strip_county(q), None, self.level):
                if last.kind != "answer":
                    break
                if not out:
                    t = "%s的資料沒有寫到，全國的一般說法是：" % self.county + t
                out.append(t)
                if self.say(t) is False:
                    break
            if not out:
                last = type(last)("refuse", hold)
                out.append(hold); self.say(hold)
        if last.kind == "ask_county":
            self.ask_q = q
        if last.kind == "answer":  # 來源和附註只印在終端，不唸出來
            if topic and not (self.topic and FOLLOW.search(text)):
                self.topic = re.sub(r"[？?。]+$", "", base)
            for d in dict.fromkeys((d["agency"], d["title"], d["needs_review"]) for d in last.sources):
                print("   來源：%s／%s%s" % (d[0], d[1], "（待核對）" if d[2] else ""))
            for n in last.notes:
                print("   附註：" + n)
        return last.kind, "".join(out)


def main():
    """eco-robot 指令（pyproject 的 project.scripts）與 python -m eco_robot.voice.chat 的進入點。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--county"); ap.add_argument("--level", default="國高中", choices=["國小", "國高中", "大專"])
    ap.add_argument("--voice", default="Hanhan"); ap.add_argument("--ptt", action="store_true"); ap.add_argument("--device", type=int)
    ap.add_argument("--text", action="store_true", help="用鍵盤打字代替說話，機器人照樣出聲回答（不需麥克風）")
    ap.add_argument("--arm", choices=["sim", "photos", "dry", "real", "aruco-dry", "aruco"], help="接上分類手臂（見 eco_robot/voice/arm_link.py）")
    ap.add_argument("--arm-detector", choices=["block", "yolo", "color"], default="color", help="dry／real：顏色積木（預設，紅綠藍黑黃五色）、圖片積木或垃圾分類模型")
    ap.add_argument("--arm-source", help="dry：改用離線影像資料夾（eco_robot.vision.handeye 存的格式），不接相機")
    a = ap.parse_args()
    if sys.platform == "win32":  # 對話中不讓電腦睡眠（ES_CONTINUOUS | ES_SYSTEM_REQUIRED）
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    from eco_robot.rag.engine import Rag
    print("載入模型…", flush=True)
    arm = None
    if a.arm:
        from eco_robot.voice.arm_link import ArmLink
        print("啟動手臂程式（%s）…" % a.arm, flush=True)
        extra = ["--detector", a.arm_detector] + (["--source", a.arm_source] if a.arm_source else [])
        arm = ArmLink(a.arm, extra=extra)  # 先啟動：辨識模型、相機和手臂回原點要一點時間
    sp = Speaker(a.voice); bot = Assistant(Rag() if a.text else load_voice_rag(), sp.say, a.county, a.level, arm=arm)
    if a.text:
        print("準備好了。打字後按 Enter，機器人會出聲回答；朗讀中按 Enter 打斷，空白行或 Ctrl+C 離開。")
        sp.say("我準備好了，請打字問我。")
        try:
            while (t := input("> ").strip()):
                bot.handle(t); bot.announce()
                if arm and arm.busy:  # 打字模式沒辦法邊等邊聽：直接按 Enter 看進度，或輸入「停止」
                    print("（手臂動作中：輸入「停止」可停下，空白 Enter 等它做完）")
                    if not (t := input("> ").strip()):
                        arm.wait_idle(300)
                    else:
                        bot.handle(t)
                    bot.announce()
        except (KeyboardInterrupt, EOFError):
            sp.stop()
        if arm:
            arm.close()
        print("結束。"); sys.exit()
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
                print("你：" + t); bot.handle(t); bot.announce()
        from eco_robot.voice.listen import Listener
        mic = Listener(a.device)
        sp.say("我準備好了，請說。"); mic.flush()
        print("（直接說話；說完停一下就會回答。朗讀中按 Enter 打斷，Ctrl+C 離開。錄音不存檔。）")
        while True:
            print("（聆聽中…）", flush=True)
            audio = mic.next(on_start=lambda: print("（收音中）", flush=True), idle=arm.has_notice if arm else None)
            if audio is None:  # 手臂做完了：沒人說話時插播
                bot.announce(); mic.flush(); continue
            t = asr.transcribe(audio)
            if not t:
                print("（沒聽清楚，略過）"); mic.flush(); continue
            print("你：" + t); bot.handle(t); mic.flush()
    except KeyboardInterrupt:
        sp.stop(); print("\n結束。")
    finally:
        if arm:
            arm.close()


if __name__ == "__main__":
    main()
