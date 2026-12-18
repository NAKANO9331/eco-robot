"""語音文字 → 指令。純規則、不經 LLM：看不懂就不動。輸出固定格式，座標由視覺決定。

手臂端（eco_robot.arm.server）用影像辨識把桌上物體分成臺灣 7 類，只撿可回收的 5 類。
這裡把說出口的物品（寶特瓶、鋁罐、紙杯…）對應到這 5 類，手臂就只撿辨識成這些類別的物體，放進各自的回收桶。"""
import re

ACTIONS = {"pick_and_place", "scan", "go_home", "pause", "resume", "stop"}
NUM = {"一": 1, "兩": 2, "二": 2, "三": 3, "四": 4, "五": 5}

# 手臂能撿的類別（與 eco_robot/arm/server.py 的 PICKABLE、config/handeye.json 的 drop_zones 相同）
PICKABLE = ("paper", "paper_container", "plastic", "metal", "glass")
CLASS_ZH = {"paper": "紙類", "paper_container": "紙容器", "plastic": "塑膠類", "metal": "金屬類", "glass": "玻璃類"}
# 說法 → 類別。依序比對，比對到就挖掉，避免「鋁箔包」又被當成「鋁箔」、「玻璃瓶」又被當成「瓶子」
ITEMS = [
    (r"鋁箔包|利樂包|紙杯|紙碗|紙餐盒|紙便當盒|飲料紙盒|紙容器", "paper_container"),
    (r"玻璃瓶子?|玻璃罐|酒瓶|玻璃類|玻璃", "glass"),
    (r"鋁罐|鐵罐|易開罐|飲料罐|罐頭|罐子|鋁箔|金屬類|金屬", "metal"),
    (r"寶特瓶|塑膠瓶|瓶子|塑膠杯|塑膠盒|塑膠餐盒|塑膠類|塑膠", "plastic"),
    (r"紙箱|紙盒|報紙|紙類|廢紙|紙張|紙", "paper"),
    (r"可回收(?:的)?(?:東西|垃圾|物品?)?|資源回收物|回收物", "recyclable"),
]
OBJ = "(%s)" % "|".join(p for p, _ in ITEMS)
# 不能撿：一般垃圾、廚餘、要另外回收或危險的東西（說了就回「不能撿」，不會變成指令）
NOT_PICK = r"衛生紙|面紙|紙巾|餐巾紙|廚餘|果皮|剩菜|剩飯|一般垃圾|電池|燈管|燈泡|鏡子|玻璃杯|破玻璃|碎玻璃|吸管|菸蒂|噴霧罐|瓦斯|農藥|藥|針|瓶裝"
VERB = r"(撿|夾|拿|收走|收起|丟進|丟到|放進|放到)"
# 「把桌上的東西分類」「開始做垃圾分類」：撿全部可回收物。要有「請／幫我／把／開始／桌」才算，免得「垃圾分類」這種話題被當成指令
SORT = re.compile(r"^(?=.*(請|幫我|幫忙|麻煩|開始|把|將|機器人|桌))(請|麻煩|幫我|幫忙|機器人|你)*(開始|去)?(幫我)?(把|將)?"
                  r"(桌上|桌面上?|這些|那些)?的?(東西|垃圾|回收物|資源回收物?)?(都|全部)?(做)?(垃圾|資源回收)?(分類|分一分|分好|整理)(一下|好|起來)?$")


def normalize(t):
    t = re.sub(r"[\s，。！？、,.!?~…「」]", "", t).replace("台", "臺")
    # 「撿」的常見同音辨識錯字；只在後面緊接瓶類或「起來」前才換，且指令一律要口頭確認
    t = re.sub(r"[檢減捡見揀簡](?=((一下|回收|起|[一兩二三四五]個|那個|這個|桌上的?|地上的?)*(寶特瓶|塑膠瓶|瓶子)))", "撿", t)
    t = re.sub(r"((?:寶特瓶|塑膠瓶|瓶子)(?:都|給我)?)[檢減捡見揀簡剪](?=起)", r"\1撿", t)
    return re.sub(r"[保寶宝][特得][瓶平評]|寶貼瓶", "寶特瓶", t)


# 「看看桌上有什麼」：2026-12-17 實測「可以看看現在桌上有什麼垃圾嗎」「看看現在桌子上有什麼」被當成問答，放寬說法
DESK = r"(桌面上?|桌子上?|桌上)"
WHAT = r"(有什麼|有甚麼|有哪些|有啥|有沒有)(東西|垃圾|回收物|可回收物|資源回收物|積木)?"
SCAN = re.compile(r"^(請|幫我|幫忙|麻煩|機器人|你)*((可以|能不能|可不可以|能)(請你|幫我)?)?(先)?(掃描|看看|看一看|看一下|檢查|查看|瞧瞧)(一下)?(現在)?%s(現在)?(%s)?(嗎|呢|吧)?$"
                  r"|^(現在)?%s(現在)?%s(嗎|呢)?$" % (DESK, WHAT, DESK, WHAT))


SCAN_LOOK = re.compile(r"看|瞧|掃描|檢查|查看|有什麼|有甚麼|有哪些|有沒有|有啥|有幾|有東西")
SCAN_ASK = re.compile(r"怎麼|如何|為什麼|為何|要不要|丟|分類|處理|放哪|放到|放進|哪一類|哪類|哪個桶|算|屬於|回收嗎|可以回收|能回收|洗|撿|夾|拿")
SCAN_GENERIC = re.compile(r"可回收物|資源回收物|回收物|垃圾|東西|積木|物品")


def is_scan(t):
    """「看桌上有什麼」的各種說法（「你現在看得到桌上有什麼垃圾嗎」）：提到桌子、有「看／有什麼」，
    沒有點名物品，也不是在問怎麼丟、怎麼分類、要不要撿（那些交給問答或撿取指令）。"""
    if SCAN.search(t):
        return True
    if not re.search(DESK, t) or not SCAN_LOOK.search(t) or SCAN_ASK.search(t):
        return False
    return not find_classes(SCAN_GENERIC.sub("", t))[0] and not re.search(NOT_PICK, t)


def is_stop(t):
    """急停：寧可誤停也不漏停。暫停另計。"""
    t = normalize(t)
    return len(t) <= 8 and "暫停" not in t and bool(re.fullmatch(r"停+", t) or re.search(r"停下|停止|急停|快停|^停|(不要|別)(再)?動|stop", t, re.I)) and not re.search(r"嗎|怎麼|為什麼|停電|停車", t)


def find_classes(t):
    """句子裡的物品 → (類別清單, 說法清單)。「可回收物」展開成全部可撿類別。"""
    classes, words = [], []
    for pat, cls in ITEMS:
        for m in re.finditer(pat, t):
            words.append(m[0])
            for c in (PICKABLE if cls == "recyclable" else (cls,)):
                if c not in classes:
                    classes.append(c)
        t = re.sub(pat, "#", t)
    return classes, list(dict.fromkeys(words))


def pick_command(classes, label, quantity, text):
    return {"intent": "pick_and_place", "classes": list(classes), "object": label, "quantity": quantity,
            "destination": "bins", "needs_confirmation": True, "text": text}


def parse(text):
    t = normalize(text)
    none = {"intent": "none", "text": text}
    if not t:
        return none
    if is_stop(t):
        return {"intent": "stop", "needs_confirmation": False, "text": text}
    for pat, intent in ((r"^(請|先|你先|機器人)*暫停(一下)?$", "pause"), (r"^(請|機器人)*繼續(剛剛的)?(動作|工作|撿)?$", "resume"),
                        (r"^(請|機器人|手臂)*(回到)?(原位|歸位|回家|初始位置)$|^(請|機器人)*手臂歸位$", "go_home"),
                        (is_scan, "scan")):
        if (pat(t) if callable(pat) else re.search(pat, t)):
            return {"intent": intent, "needs_confirmation": intent in ("resume", "go_home"), "text": text}
    if SORT.match(t) and not re.search(NOT_PICK, t):
        return pick_command(PICKABLE, "可回收物", "all", text)
    t = re.sub(r"^(現在|那|那就|好)+(?=.)", "", t)
    # 「有幾個寶特瓶就撿幾個」＝全部；「回收三個寶特瓶」「幫我回收桌上所有可回收物」＝撿（只認有數量的說法，「回收寶特瓶要洗嗎」不算）
    t = re.sub(r"^(桌上|地上)?(有)?幾(個|支|瓶|罐)%s?(就|都)(撿|夾|拿)幾(個|支|瓶|罐)%s?$" % (OBJ, OBJ), lambda m: "撿全部" + (re.search(OBJ, m[0]) or ["寶特瓶"])[0], t)
    t = re.sub(r"^(請|幫我|麻煩)?(去)?回收(?=(桌上的?|桌面上?的?)?([一二兩三四五1-5](個|支|瓶|罐)|全部的?|所有的?|這些|那些)%s)" % OBJ, r"\1撿", t)
    # 「幫我回收塑膠」「請回收桌上的金屬」：沒說數量＝桌上看得到的這類全部撿（要有請求的字，「回收塑膠要洗嗎」不算）
    t = re.sub(r"^((?:請|幫我|幫忙|麻煩|機器人|你)+)(去)?回收(桌上的?|桌面上?的?)?(?=%s(吧|一下)?$)" % OBJ, r"\1撿全部", t)
    polite = re.sub(r"^(你)?(可以|能不能|可不可以|能)(請你)?(幫我|幫忙|替我)", "幫我", t)
    polite = re.sub(r"嗎$", "", polite) if polite != t else t
    # 否定、疑問、假設、轉述、過去式：一律不當指令
    if re.search(r"不|別|勿|沒|未|怎麼|如何|為什麼|為何|誰|多少|哪|嗎|呢|什麼|會|如果|要是|假如|說|昨|剛才|剛剛|之前|已經|[撿夾拿]了", polite):
        return none
    if not re.match(r"^(機器人|請|麻煩|幫我|幫忙|去|把|將|撿|夾|拿)", polite) or not re.search(VERB, polite):
        return none
    bad = re.search(NOT_PICK, polite)
    classes, words = find_classes(polite)
    if bad or not classes:
        return {"intent": "unsupported", "item": bad[0] if bad else None, "text": text}
    m = re.search(r"([一二兩三四五1-5])(個|支|隻|瓶|罐|張|包)", polite)
    q = (NUM.get(m[1]) or int(m[1])) if m else "all" if re.search(r"所有|全部|都", polite) else 1
    label = "可回收物" if any(re.fullmatch(ITEMS[-1][0], w) for w in words) else "和".join(words)
    return pick_command(classes, label, q, text)


def valid(c):
    if c.get("intent") not in ACTIONS:
        return False
    if c["intent"] != "pick_and_place":
        return True
    cl = c.get("classes")
    return (isinstance(cl, list) and cl and len(set(cl)) == len(cl) and all(x in PICKABLE for x in cl)
            and c.get("destination") == "bins" and (c.get("quantity") == "all" or c.get("quantity") in range(1, 6))
            and c.get("needs_confirmation") is True)


def describe(c):
    """確認用的說法：「我要撿起兩個寶特瓶，放到塑膠類回收桶，對嗎？」"""
    q = c.get("quantity")
    n = "全部的" if q == "all" else "%s個" % "一兩三四五"[q - 1]
    if set(c["classes"]) == set(PICKABLE):
        return "我要把桌上%s可回收物撿起來，依分類放進各自的回收桶，對嗎？" % n
    bins = "、".join(CLASS_ZH[x] for x in c["classes"])
    return "我要撿起%s%s，放到%s回收桶，對嗎？" % (n, c["object"], bins)


def confirmed(text):
    t = normalize(text)
    return not re.search(r"不|沒|別|等|停|錯|取消", t) and bool(re.fullmatch(r"(對|是|好|確定|沒錯|可以|對的|是的|好的|對啊|開始)+", t))


def declined(text):
    """明確要求不要動作（不是問句）。"""
    t = normalize(text)
    return bool(re.search(r"^(請|先|還|千萬|你)*(不要|不用|別|不可以)", t) and re.search(VERB, t) and re.search(OBJ, t) and not re.search(r"嗎|怎麼|為什麼|什麼|要不要", t))
