"""第五批（v5）：驗證相關度門檻。在改程式（加門檻）之前寫定並凍結。
answer：口語問法、前幾輪沒用過的物品；chat：學生對機器人說的閒聊，與環保無關，應拒答；
near：閒聊但提到語料裡有的物品（「我喜歡吃芒果」），應拒答，最難。"""
import glob, hashlib, json, re
from pathlib import Path
R = Path(__file__).resolve().parents[2]
N, C = "全國", "彰化縣"
A = [("彰化的橡皮筋要丟哪裡", C, "橡皮筋"), ("彰化拜拜用的點香器可以回收嗎", C, "點香器"), ("彰化買水果的網袋要怎麼丟", C, "蔬果網袋"),
     ("彰化吃剩的芒果籽算廚餘嗎", C, "芒果籽"), ("彰化的雨傘壞掉了要怎麼丟", C, "雨傘"), ("彰化用過的免洗筷可以回收嗎", C, "免洗筷"),
     ("彰化的牛奶盒要怎麼回收", C, "牛奶盒"), ("彰化的舊電風扇可以給清潔隊嗎", C, "電風扇"), ("彰化的牙膏軟管可以回收嗎", C, "牙膏"),
     ("彰化的鋁箔紙可以回收嗎", C, "鋁箔紙"), ("彰化的舊書包要丟哪", C, "書包"), ("彰化的充電線壞了怎麼處理", C, "充電線"),
     ("彰化的延長線可以回收嗎", C, "延長線"), ("彰化的烤箱壞了要怎麼丟", C, "烤箱"), ("彰化的紙尿布可以回收嗎", C, "紙尿布"),
     ("雷射印表機的碳粉匣可以回收嗎", N, "碳粉匣"), ("腳踏車的內胎要回收嗎", N, "內胎"), ("中藥的容器可以回收嗎", N, "中藥"),
     ("舊手機和充電器要怎麼回收", N, "行動電話"), ("廢紙要怎麼回收", N, "廢紙"), ("微波爐壞掉要怎麼處理", N, "微波爐"),
     ("化妝品瓶子裡面還有剩要怎麼回收", N, "化妝品"), ("舊電腦拆下來的硬碟可以單獨回收嗎", N, "硬碟"), ("哪些電池不能回收", N, "不接受回收"),
     ("廢乾電池回收以後會變成什麼", N, "再生"), ("新北的乾淨塑膠袋可以回收嗎", "新北市", "塑膠袋"), ("宜蘭的鋁箔包可以回收嗎", "宜蘭縣", "鋁箔包"),
     ("宜蘭的光碟片可以回收嗎", "宜蘭縣", "光碟"), ("高雄的筆記型電腦壞了可以回收嗎", "高雄市", "筆記型電腦"), ("大型家具搬不出去清潔隊會幫忙搬嗎", N, "大型家具")]
CHAT = ["我今天好累", "我肚子好餓喔", "你喜歡吃什麼", "你幾歲了", "講一個笑話給我聽", "唱一首歌好不好", "我們下課要去打球", "我數學考試考不好",
        "好無聊喔", "我家的貓很可愛", "明天要不要上學", "老師說要交作業", "我想回家", "你會不會跳舞", "今天午餐吃什麼", "我最喜歡的顏色是藍色",
        "一加一等於多少", "你住在哪裡", "我好想睡覺", "你是男生還是女生", "我們來玩猜拳", "外面在下雨嗎", "你可以陪我聊天嗎", "剛剛那題我聽懂了"]
NEAR = ["我喜歡吃芒果", "我的鉛筆不見了", "我家有一台新的洗衣機", "我昨天買了一個新書包", "我想喝珍珠奶茶", "我媽媽在用微波爐熱便當"]
out = [dict(q=q, type="answer", county=c, gold=g) for q, c, g in A]
out += [dict(q=q, type="refuse", cat="chat") for q in CHAT] + [dict(q=q, type="refuse", cat="near") for q in NEAR]
D = [json.loads(l) for l in (R / "data/processed/corpus.jsonl").read_text(encoding="utf-8").splitlines()]
old = {json.loads(l).get("q") for f in glob.glob(str(R / "eval/questions/*.jsonl")) if "_v5" not in f for l in open(f, encoding="utf-8")}
for x in out:
    x["split"] = "test5"
    if x["q"] in old:
        raise SystemExit("舊題重複：" + x["q"])
    if x["type"] == "answer" and not any(d["index"] and d["county"] == x["county"] and re.search(x["gold"], d["text"]) for d in D):
        raise SystemExit("沒有語料：" + x["q"])
s = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out)
(R / "eval/questions/questions_v5.jsonl").write_text(s, encoding="utf-8", newline="\n")
print(len(out), len(A), len(CHAT), len(NEAR), hashlib.sha256(s.encode()).hexdigest()[:16])
