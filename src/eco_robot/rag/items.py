"""物品名辨識：從問題找出物品，展開同義詞，判斷一筆資料有沒有提到該物品。

物品詞表從語料自動建立（標題「－」後的物品、「物品：」欄、以「、」分隔的清單），
再加上下面人工整理的口語說法。全部是確定性的字串比對，不用模型。
"""
import re

norm = lambda s: s.replace("台", "臺")

# 口語或常見說法 → 語料裡的官方寫法（單向展開；真正的同義詞兩邊都列）。
SYN = {
    "寶特瓶": ["保特瓶", "PET"], "保特瓶": ["寶特瓶"], "塑膠瓶": ["寶特瓶", "塑膠容器"],
    "保麗龍": ["發泡塑膠", "保利龍", "發泡PS"], "保利龍": ["保麗龍"],
    "利樂包": ["鋁箔包"], "牛奶盒": ["鋁箔包", "紙容器"], "易開罐": ["鋁罐", "鐵罐"],
    "汽水罐": ["鋁罐"], "罐頭": ["鐵罐", "鐵容器"],
    "紙杯": ["紙容器"], "紙碗": ["紙容器"], "紙盒": ["紙容器"], "便當盒": ["餐盒", "紙容器"],
    "手搖杯": ["飲料杯"], "飲料杯": ["一次用飲料杯"], "塑膠杯": ["塑膠容器"],
    "電池": ["乾電池"], "鋰電池": ["二次鋰電池", "乾電池"], "充電電池": ["二次電池", "乾電池"],
    "行動電源": ["二次鋰電池"],
    "日光燈": ["燈管", "照明光源"], "燈管": ["日光燈", "照明光源"], "燈泡": ["照明光源"], "省電燈泡": ["螢光燈泡", "照明光源"],
    "體溫計": ["水銀體溫計", "含汞"], "溫度計": ["水銀溫度計", "水銀體溫計", "含汞"], "水銀體溫計": ["含汞"],
    "瓦斯桶": ["瓦斯鋼瓶", "氣體鋼瓶"], "瓦斯鋼瓶": ["氣體鋼瓶"],
    "農藥瓶": ["農藥廢容器", "農藥空容器", "農藥容器"], "農藥罐": ["農藥廢容器", "農藥空容器", "農藥容器"],
    "殺蟲劑": ["環境衛生用藥", "噴霧罐"], "噴霧罐": ["高壓瓶"],
    "過期藥": ["廢舊藥品", "剩餘藥品", "藥品"], "藥": ["藥品", "成藥"], "藥瓶": ["藥品容器"], "藥罐": ["藥品容器"],
    "筆電": ["筆記型電腦"], "平板": ["平板電腦"], "手機": ["行動電話"],
    "舊衣服": ["舊衣"], "衣服": ["舊衣"], "床墊": ["彈簧床"], "彈簧床": ["床墊"],
    "沙發": ["大型廢棄物", "巨大垃圾"], "衣櫃": ["大型廢棄物", "巨大垃圾"], "家具": ["大型廢棄物", "巨大垃圾"],
    "陶瓷碗": ["陶瓷餐具", "陶磁製品", "陶瓷製品", "陶瓷"], "瓷碗": ["陶瓷餐具", "陶瓷"], "馬克杯": ["陶瓷杯"],
    "腳踏車": ["自行車"], "自行車": ["腳踏車"], "單車": ["腳踏車"], "雨傘": ["雨傘骨架"],
    "光碟": ["光碟片"], "紙尿褲": ["尿布"], "尿布": ["紙尿褲"], "煙蒂": ["菸蒂"],
    "舊書": ["書籍"], "課本": ["書籍"], "鋁箔紙": ["錫箔紙"], "錫箔紙": ["鋁箔紙"],
    "臉盆": ["塑膠盆"], "茶葉": ["茶葉渣"], "咖啡渣": ["咖啡"], "骨頭": ["骨"], "雞骨頭": ["骨頭", "骨"],
    "玻璃瓶": ["玻璃容器"], "玻璃罐": ["玻璃容器"], "水銀溫度計": ["水銀體溫計", "含汞"], "鞋子": ["鞋類"], "球鞋": ["鞋類"],
    "碗": ["陶瓷餐具", "瓷類食器", "陶瓷"], "破碗": ["陶瓷餐具", "瓷類食器", "陶瓷"], "盤子": ["陶瓷餐具", "瓷類食器"],
}
# 不是物品的詞：出現在清單裡也不收
GENERIC = set("""垃圾 回收 資源回收 資源 分類 東西 物品 物件 清潔隊 清潔隊員 環保 一般垃圾 容器 問題 規定 方式 時間 地方 處理
回收車 垃圾車 資源回收車 環保局 公所 民眾 其他 以上 以下 包裝 外包裝 材質 項目 本市 本縣 回收物 可回收 不可回收
為什麼 什麼 學校 每年 今天 明天 下課 顏色 智慧 方法 注意 注意事項 說明 資料 回收率 回收場 回收商 業者""".split())
MATERIALS = "塑膠 玻璃 陶瓷 不鏽鋼 鐵 鋁 紙 木頭 木 布 竹 金屬".split()
MATERIAL = re.compile(r"^(%s)(.+)$" % "|".join(sorted(MATERIALS, key=len, reverse=True)))
# 「○○可以回收嗎」去掉問法，留下物品片語
LEAD = re.compile(r"^(請問|那|那麼|還有|我們?家(裡|中)?的?|家裡的?|學校的?|我們?|有|一(個|些|堆|袋|包|台|臺|支|把|張|件)|幾個|舊的|壞掉的|破掉的|壞的|用過的|吃剩的|沒用完的|不要的|過期的|這些|這個|那個|的|拜拜(用)?的|舊(?=[一-鿿]{2})|破(?=[一-鿿]{2}))+")
TAIL = re.compile(r"(可不可以|可以|能不能|能|要不要|要|該|應該|是不是|是|算|屬於|怎麼|如何|怎樣|丟|回收|處理|分類|歸類|放|拿|交|給|有沒有|哪|幾|星期|禮拜|"
                  r"用完|破了|破掉(?!的)|壞了|壞掉(?!的)|不能|不可|不會|多少|很多|多個|一堆|超過|還有剩|有哪|有什麼|有幾|也|都|呢|嗎).*$")
# 語料裡句子多、物品清單少的類型不收詞，避免「環境教育」「申請」這類詞被當成物品
VOCAB_KINDS = {"county", "table", "web"}


NOT_ITEM = re.compile(r"回收|丟|處理|分類|規定|清潔隊|請|應|可以|須|需")  # 「玻璃瓶回收」這類片段不是物品名


def _ok(x):
    return (2 <= len(x) <= 8 and re.fullmatch(r"[一-鿿A-Za-z0-9]+", x) and re.search(r"[一-鿿]", x) and x not in GENERIC
            and not x.isdigit() and not (NOT_ITEM.search(x) and x not in SYN))


def _clean(x):
    x = re.sub(r"^\d+[.、]?", "", x.strip())
    x = re.sub(r"^(例如|諸如|如|包括|包含|含|及|和|或|與|以及)", "", x)
    return re.sub(r"(等等|等)$", "", x)


def build_vocab(docs):
    """從語料收集物品名。"""
    v = set()
    for d in docs:
        if d["kind"] not in VOCAB_KINDS and not d["title"].startswith("一般廢棄物回收項目排出方式"):
            continue
        names = []
        m = re.search(r"－(.+)$", d["title"])
        if m:
            names += re.split("[、，,]", re.sub(r"\s.*$", "", m[1]))
        t = re.sub(r"[（(][^）)]{0,30}[）)]", "", norm(d["text"]))
        m = re.search(r"物品：(\S+)", t)
        if m:
            names += re.split("[、，,]", m[1])
        for clause in re.split(r"[，。：:；;\s「」|｜\[\]]", t):
            if "、" in clause:
                names += clause.split("、")
        for x in map(_clean, names):
            if _ok(x):
                v.add(x)
                if x.startswith("廢") and _ok(x[1:]):
                    v.add(x[1:])
    v |= {k for k in SYN if _ok(k)}
    return v


def _maximal(terms):
    terms = set(terms)
    return [t for t in terms if not any(t != u and t in u for u in terms)]


def _phrase_ok(p):
    return 2 <= len(p) <= 6 and re.fullmatch(r"[一-鿿]+", p) and p not in GENERIC


def find(q, vocab, places=()):
    """問題裡的物品名（最長匹配）。places：地名（縣市、鄉鎮），不算物品。"""
    q = norm(q)
    p = q
    for x in sorted(places, key=len, reverse=True):
        p = p.replace(x, " ")
    found = set(_maximal(t for t in vocab if t in p and t not in places))
    p = re.sub(r"[，,。？?！!\s]", "", p)
    p = LEAD.sub("", TAIL.sub("", p))
    if "的" in p:  # 「冰淇淋的紙盒」→ 紙盒；「中藥的容器」→ 中藥容器
        head = p.split("的")[-1]
        p = head if _phrase_ok(head) else p.replace("的", "")
    if _phrase_ok(p) or (p in SYN and not found):  # 問法去掉後剩下的片語
        found.add(p)
    out = _maximal(found)
    # 只剩材質詞（塑膠、玻璃…）而且還有別的物品，就丟掉材質詞
    if len(out) > 1:
        out = [t for t in out if t not in MATERIALS] or out
    return sorted(out, key=q.find)


def variants(terms):
    """物品名展開成要在資料裡找的寫法。"""
    vs, syn = set(), set()  # syn：人工指定的寫法，材質詞（陶瓷）也保留
    for t in terms:
        vs.add(t)
        syn.update(SYN.get(t, []))
        if t.startswith("廢") and len(t) >= 3:  # 廢燈管 → 燈管的寫法
            vs.add(t[1:]); syn.update(SYN.get(t[1:], []))
        m = MATERIAL.match(t)
        if m and len(m[2]) >= 2:  # 塑膠臉盆 → 臉盆、塑膠盆
            vs.update([m[2], m[1] + m[2][-1]])
            syn.update(SYN.get(m[2], []))
    return {v for v in vs if len(v) >= 2 and v not in GENERIC and v not in MATERIALS} | {v for v in syn if len(v) >= 2}


def backoff(terms, vocab, longest=False):
    """片語在資料裡找不到時，改用片語裡較短的物品名（「陶瓷餐具」→「餐具」）。
    longest：只留最長的（「寵物飼料袋」→「飼料袋」，不要再加「飼料」：會把廚餘做飼料的資料也拉進來）。"""
    out = {t for p in terms for t in vocab if t != p and t in p and t not in MATERIALS and t not in GENERIC}
    return set(_maximal(out)) if longest else out


def mentions(doc, vs):
    s = norm(doc["title"] + doc["text"])
    return any(v in s for v in vs)
