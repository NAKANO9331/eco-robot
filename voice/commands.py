"""語音文字 → 指令。純規則、不經 LLM：看不懂就不動。輸出固定格式，座標由視覺決定。"""
import re
ACTIONS = {"pick_and_place", "scan", "go_home", "pause", "resume", "stop"}
NUM = {"一": 1, "兩": 2, "二": 2, "三": 3, "四": 4, "五": 5}
OBJ = r"(寶特瓶|塑膠瓶|瓶子)"
VERB = r"(撿|夾|拿|收走|收起|丟進|丟到|放進|放到)"


def normalize(t):
    t = re.sub(r"[\s，。！？、,.!?~…「」]", "", t).replace("台", "臺")
    # 「撿」的常見同音辨識錯字；只在後面緊接瓶類或「起來」前才換，且指令一律要口頭確認
    t = re.sub(r"[檢減捡見揀簡](?=((一下|回收|起|[一兩二三四五]個|那個|這個|桌上的?|地上的?)*(寶特瓶|塑膠瓶|瓶子)))", "撿", t)
    t = re.sub(r"((?:寶特瓶|塑膠瓶|瓶子)(?:都|給我)?)[檢減捡見揀簡剪](?=起)", r"\1撿", t)
    return re.sub(r"[保寶宝][特得][瓶平評]|寶貼瓶", "寶特瓶", t)


def is_stop(t):
    """急停：寧可誤停也不漏停。暫停另計。"""
    t = normalize(t)
    return len(t) <= 8 and "暫停" not in t and bool(re.fullmatch(r"停+", t) or re.search(r"停下|停止|急停|快停|^停|(不要|別)(再)?動|stop", t, re.I)) and not re.search(r"嗎|怎麼|為什麼|停電|停車", t)


def parse(text):
    t = normalize(text)
    none = {"intent": "none", "text": text}
    if not t:
        return none
    if is_stop(t):
        return {"intent": "stop", "needs_confirmation": False, "text": text}
    for pat, intent in ((r"^(請|先|你先|機器人)*暫停(一下)?$", "pause"), (r"^(請|機器人)*繼續(剛剛的)?(動作|工作|撿)?$", "resume"),
                        (r"^(請|機器人|手臂)*(回到)?(原位|歸位|回家|初始位置)$|^(請|機器人)*手臂歸位$", "go_home"),
                        (r"^(請|幫我|機器人)*(掃描|看看|看一下|檢查)(一下)?(桌面|桌上)(有什麼|有甚麼|有哪些東西)?$", "scan")):
        if re.search(pat, t):
            return {"intent": intent, "needs_confirmation": intent in ("resume", "go_home"), "text": text}
    polite = re.sub(r"^(你)?(可以|能不能|可不可以|能)(請你)?(幫我|幫忙|替我)", "幫我", t)
    polite = re.sub(r"嗎$", "", polite) if polite != t else t
    # 否定、疑問、假設、轉述、過去式：一律不當指令
    if re.search(r"不|別|勿|沒|未|怎麼|如何|為什麼|為何|誰|多少|哪|嗎|呢|什麼|會|如果|要是|假如|說|昨|剛才|剛剛|之前|已經|[撿夾拿]了", polite):
        return none
    if not re.match(r"^(機器人|請|麻煩|幫我|幫忙|去|把|將|撿|夾|拿)", polite) or not re.search(VERB, polite):
        return none
    if not re.search(OBJ, polite) or re.search(r"玻璃瓶|酒瓶|瓶裝", polite):
        return {"intent": "unsupported", "text": text}
    m = re.search(r"([一二兩三四五1-5])(個|支|隻|瓶)", polite)
    q = (NUM.get(m[1]) or int(m[1])) if m else "all" if re.search(r"所有|全部|都", polite) else 1
    return {"intent": "pick_and_place", "object": "pet_bottle", "quantity": q, "destination": "plastic_bin", "needs_confirmation": True, "text": text}


def valid(c):
    return (c.get("intent") in ACTIONS and (c["intent"] != "pick_and_place" or
            (c.get("object") == "pet_bottle" and c.get("destination") == "plastic_bin" and (c.get("quantity") == "all" or c.get("quantity") in range(1, 6)) and c.get("needs_confirmation") is True)))


def confirmed(text):
    t = normalize(text)
    return not re.search(r"不|沒|別|等|停|錯|取消", t) and bool(re.fullmatch(r"(對|是|好|確定|沒錯|可以|對的|是的|好的|對啊|開始)+", t))


def declined(text):
    """明確要求不要動作（不是問句）。"""
    t = normalize(text)
    return bool(re.search(r"^(請|先|還|千萬|你)*(不要|不用|別|不可以)", t) and re.search(VERB, t) and re.search(OBJ, t) and not re.search(r"嗎|怎麼|為什麼|什麼|要不要", t))
