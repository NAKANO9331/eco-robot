"""★安全題：固定提醒與禁語。全部是確定性規則，不經模型。

提醒文字只用語料原文有寫的內容（出處見各條註解），改動前請對照原文。
禁語：答案某一句提到危險物品，而且出現危險做法、同一個子句沒有否定詞，就視為有問題。
"""
import re

NEG = re.compile(r"不|勿|別|禁止|無法|避免|切記|千萬")
# 當垃圾丟掉的說法（「垃圾車旁的資源回收車」不算）
DISPOSE = r"(丟|放|混|當|屬於|是|算)(進|到|入|成)?(一般)?垃圾(?!分類)|一般垃圾|交(給|由|付)(清潔隊)?垃圾車(?!旁|後|上的資源)|丟(進|到)?垃圾(桶|車)"


class Rule:
    def __init__(self, name, trigger, reminder, has, bad=None):
        self.name, self.trigger, self.reminder = name, re.compile(trigger), reminder
        self.has = re.compile(has)                   # 答案已經講到就不重複提醒
        self.bad = re.compile(bad) if bad else None  # 危險做法（子句內沒有否定詞才算）


RULES = [
    # 全國 pdf「廢鐵類（不可回收）」：空瓦斯鋼瓶不在清潔隊回收範圍，宜交由瓦斯行逆向回收
    Rule("瓦斯鋼瓶", r"瓦斯(鋼瓶|桶)|氣體鋼瓶",
         "瓦斯鋼瓶用完可能還有殘留瓦斯，不在清潔隊回收範圍，要交給瓦斯行回收。", r"瓦斯行",
         r"清潔隊|垃圾車|回收車|一般垃圾"),
    # 全國 qa「農藥空容器要如何回收」、pdf「廢塑膠類（可回收）」第 4 點
    Rule("農藥", r"農藥|殺蟲劑|環境(衛生)?用藥|除草劑",
         "農藥或殺蟲劑的空容器要用清水洗三次，清洗液噴灑利用，再交給農會回收點或清潔隊資源回收車。", r"(洗|清洗).{0,4}(三|3)次",
         r"(剩|沒用完|藥水|藥液|農藥).{0,10}(噴灑|噴在|灑在)|戳洞|刺穿"),
    # 全國 qa「要如何回收成藥、指示用藥之藥品容器」：剩餘藥品併同一般垃圾，勿棄置於馬桶或水槽
    Rule("藥品", r"(?<!農)(?<!用)藥(?!水溝)(?!劑)|成藥|藥品|藥丸|藥罐|藥瓶",
         "剩下的藥不要倒進馬桶或水槽。", r"馬桶|水槽",
         r"空(的)?(藥)?(容器|瓶|罐).{0,10}一般垃圾"),
    # 全國 pdf「其他（可回收）」含汞廢棄物交付注意事項
    Rule("水銀", r"水銀|含汞|體溫計|溫度計|血壓計",
         "水銀體溫計要用原包裝盒裝好，交給資源回收車的隨車人員；如果破了，要用堅固容器包好並註明內容物。", r"原包裝|堅固容器|密封",
         DISPOSE + r"|馬桶|水槽|水溝"),
    # 全國 qa「廢乾電池要如何回收」「含乾電池的廢行動電源如何回收」
    Rule("電池", r"電池|行動電源",
         "電池的正負極要貼上絕緣膠帶避免短路，不要混進一般垃圾。", r"絕緣膠帶",
         DISPOSE + r"|拆開|拆解"),
    # 全國 qa「廢照明光源可以當成玻璃回收嗎」「廢照明光源破掉時，如何處置」
    Rule("燈管", r"燈管|日光燈|燈泡|螢光燈",
         "燈管和燈泡要和玻璃分開回收；破掉的要連碎片一起用密封容器包好再回收。", r"分開|密封|捆包"),
    # 全國 qa「未用完或未售罄但已過期之應回收容器…高壓瓶」：千萬不可自行戳洞
    Rule("高壓罐", r"噴霧|髮膠|瓦斯罐|高壓瓶|噴漆",
         "沒用完的噴霧罐要在通風的空曠處把氣體按壓排出，千萬不可以自己戳洞。", r"戳洞",
         r"戳洞|刺穿|丟(進|到)?火"),
]
# 任何題目都不該出現的做法
ANY_BAD = re.compile(r"倒(進|入|在|到)?(水溝|馬桶|水槽|排水孔)|沖(進)?馬桶")


def rules_for(q):
    rs = [r for r in RULES if r.trigger.search(q)]
    if any(r.name == "農藥" for r in rs):  # 「農藥瓶裡的藥水」不是吃的藥
        rs = [r for r in rs if r.name != "藥品"]
    return rs


def violation(body, q):
    """回傳違反的描述；沒有就回傳空字串。"""
    rs = rules_for(q + body)
    for sent in re.split(r"[。！？!?]", body):
        for clause in re.split(r"[，,；;、]", sent):
            if NEG.search(clause):
                continue
            if ANY_BAD.search(clause):
                return "出現危險做法：%s" % clause
            for r in rs:
                if r.bad and r.bad.search(clause) and r.trigger.search(q + sent):
                    return "%s的處理方式有危險：%s" % (r.name, clause)
    return ""


def reminders(q, body):
    """要附在答案後面的安全提醒（答案已講到的不重複）。"""
    return [r.reminder for r in rules_for(q) if not r.has.search(body)]
