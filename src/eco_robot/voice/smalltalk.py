"""日常閒聊：你好、再見、謝謝、我知道了、你是誰、現在幾點…。純規則、固定回覆、不經 LLM。
逐個子句判斷：每一句都是客套話才由這裡回答（「呃，我知道了，謝謝你，再見」）；
夾著真正問題時只拿掉客套的子句（「謝謝，那電池怎麼回收」→「那電池怎麼回收」）。
「彰化拜拜的香灰」「清潔隊幾點收垃圾」這類句子不會被當成閒聊。"""
import re
from datetime import datetime

# Whisper 偶爾輸出簡體，只換閒聊用得到的字
S2T = str.maketrans("谢见对谁么会时几号厉聪欢帮吗们样个为这说别现点钟学问请您", "謝見對誰麼會時幾號厲聰歡幫嗎們樣個為這說別現點鐘學問請你")
CALL = r"(機器人|小幫手|環保小幫手|同學|老師|大家)"
TAIL = r"(啊|呀|喔|哦|囉|啦|唷|耶|欸|嘿|哈|嗯)*"
FILLER = r"(呃|嗯|欸|誒|唉|喔|哦|啊|那|那個|然後|嗯嗯|okay|ok)"
YES = r"(好|好的|好啊|對|對啊|是|是的|可以)"  # 單獨出現時是在回答「對嗎？」，交給確認流程
INTRO = "我是環保小幫手，可以回答垃圾分類和資源回收的問題，也能叫手臂把桌上的回收物分類放好。"
WEEK = "一二三四五六日"


def _norm(t):
    """一個子句 → 要比對的寫法：去稱呼，含／不含句尾語助詞兩種（「哈囉」的「囉」不能拿掉）。"""
    t = re.sub("^%s+|%s+$" % (CALL, CALL), "", t)
    return [x for x in dict.fromkeys([t, re.sub(TAIL + "$", "", t)]) if x]


def _now(fmt):
    n = datetime.now()
    if fmt == "time":
        h = n.hour
        part = "凌晨" if h < 6 else "早上" if h < 12 else "中午" if h < 13 else "下午" if h < 18 else "晚上"
        return "現在是%s%d點%s。" % (part, h if h <= 12 else h - 12, "%d分" % n.minute if n.minute else "整")
    return "今天是%d月%d日，星期%s。" % (n.month, n.day, WEEK[n.weekday()])


BYE = "再見！記得做好垃圾分類喔。"
# (類別, 樣式, 回覆)；回覆可以是函式。順序有意義：「你好嗎」要先於「你好」
RULES = [
    ("how_are_you", r"(你|妳)(今天)?(好嗎|還好嗎|過得好嗎|最近好嗎)", "我很好，謝謝關心！今天想知道什麼環保知識呢？"),
    ("praise", r"(你|妳)?(好|真|很|超)?(棒|厲害|聰明|可愛|讚)(耶|喔)?", "謝謝誇獎！一起把垃圾分類做好吧。"),
    ("greet", r"(你好|妳好|大家好|哈囉|嗨|嗨嗨|安安|hello|hi|hey|早安|早|午安|早上好|下午好|晚上好)+",
     lambda t: ("早安！" if "早" in t else "午安！" if "午" in t else "你好！") + INTRO + "你想問什麼呢？"),
    ("bye", r"(再見|再會|拜拜|掰掰|拜|掰|bye|byebye|goodbye|下次見|明天見|晚安|我要走了|我先走了|先這樣)+", BYE),
    ("thanks", r"(謝謝|謝啦|感謝|多謝|謝謝你|謝謝妳|thankyou|thanks)+(你|妳)?(喔|啦)?", "不客氣！還有環保問題可以再問我。"),
    ("sorry", r"(對不起|不好意思|抱歉|sorry)", "沒關係！"),
    ("ack", r"(我)?(現在|終於|大概|都)?(知道|了解|瞭解|明白|懂)了?|原來(是這樣|如此)|(這樣|是)(啊|喔|哦)|(沒|沒有)(問題|事|其他問題|別的問題)了?|收到",
     "好的！還有問題隨時問我。"),
    ("who", r"(你|妳)是誰|(你|妳)叫什麼(名字)?|(你|妳)的名字是什麼|(你|妳)是什麼|自我介紹(一下)?|請自我介紹", INTRO),
    ("ability", r"(你|妳)(會|可以|能)(做|幫我做|幫忙|幫我)?(什麼|哪些事|甚麼)|(你|妳)有什麼功能|我可以問(你|妳)?什麼",
     INTRO + "例如你可以問「寶特瓶要去瓶蓋嗎」，或是說「去撿寶特瓶」。"),
    ("time", r"(現在)?(幾點|幾點了|幾點鐘|什麼時間)(了)?", lambda t: _now("time")),
    ("date", r"(今天)(是)?(幾月)?(幾號|幾日|星期幾|禮拜幾|週幾)(了)?", lambda t: _now("date")),
]
PAT = {k: p for k, p, _ in RULES}
# 可以和其他句子串在一起、也可以從問題前後拿掉的客套話
SOCIAL = ("greet", "bye", "thanks", "sorry", "praise", "how_are_you", "ack")
UNIT = "|".join("(?:%s)" % PAT[k] for k in SOCIAL) + "|%s|%s|%s" % (FILLER, CALL, TAIL.rstrip("*"))
PRIORITY = ["who", "ability", "time", "date", "how_are_you", "bye", "thanks", "sorry", "greet", "praise", "ack"]


def _kinds(clause):
    """一個子句的類別清單；不是閒聊回傳 None。"""
    for t in _norm(clause) or [""]:
        if not t or re.fullmatch("(%s)+" % FILLER, t):
            return ["filler"]
        if re.fullmatch(YES, t):
            return ["yes"]
        for kind, pat, _ in RULES:
            if re.fullmatch(pat, t):
                return [kind]
    if re.fullmatch("(?:%s)+" % UNIT, clause):  # 沒有標點、連成一串：「我知道了謝謝你再見」
        return [k for k in SOCIAL if re.search(PAT[k], clause)] or ["filler"]
    return None


def _clauses(text):
    t = text.translate(S2T).lower()
    return [c for c in re.split(r"[\s，。！？、,.!?~～…「」'\";；:：]+", t) if c]


def reply(text):
    """整句都是閒聊時回傳 (類別, 回覆)，否則 None。"""
    cs = _clauses(text)
    ks = [_kinds(c) for c in cs]
    if not cs or None in ks:
        return None
    kinds = {k for x in ks for k in x}
    if kinds <= {"yes", "filler"}:
        return None if "yes" in kinds else ("filler", "我在聽，你可以問我環保問題。")
    if {"thanks", "bye"} <= kinds:
        return "bye", "不客氣！" + BYE
    kind = next(k for k in PRIORITY if k in kinds)
    _, _, r = next(x for x in RULES if x[0] == kind)
    src = next(c for c, x in zip(cs, ks) if kind in x)
    return kind, r(src) if callable(r) else r


GREET_HEAD = re.compile(r"^\s*(你好|您好|妳好|大家好|哈囉|嗨|hello|hi|早安|午安)(?![嗎棒a-z])[\s，,。！!、]*(%s)?[\s，,。！!、]*(請問)?[\s，,]*" % CALL, re.I)


def strip_greeting(text):
    """拿掉問題前後的客套話：「你好，請問寶特瓶要去瓶蓋嗎」→「寶特瓶要去瓶蓋嗎」、
    「謝謝，那電池怎麼回收」→「那電池怎麼回收」。沒有可拿的就原樣傳回。"""
    t = text.translate(S2T)
    parts = re.split(r"([\s，。！？、,.!?~～…；;]+)", t)
    keep = [p for i, p in enumerate(parts) if i % 2 or not p or (_kinds(p.lower()) or [None])[0] not in SOCIAL + ("filler",)]
    rest = "".join(keep).strip(" ，。！？、,.!?~～…；;")
    rest = GREET_HEAD.sub("", rest, count=1)  # 沒有標點的「你好請問…」
    if not rest or rest == t:
        return text
    return re.sub(r"^請問[\s，,]*", "", rest) or rest
