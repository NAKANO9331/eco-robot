"""語音測試集（在寫辨識與指令程式前凍結）。用 macOS 臺灣語音合成；只能測流程，不能代表真人與兒童。"""
import hashlib, json, subprocess
from pathlib import Path
R = Path(__file__).resolve().parents[2]
VOICES = ["Meijia", "Eddy (中文（台灣）)", "Flo (中文（台灣）)", "Grandma (中文（台灣）)", "Reed (中文（台灣）)", "Sandy (中文（台灣）)"]
CMD = [  # 說法, 預期
 ("去撿回收寶特瓶", "pick_and_place"), ("幫我把寶特瓶撿起來", "pick_and_place"), ("請夾起桌上的寶特瓶", "pick_and_place"), ("撿兩個寶特瓶", "pick_and_place"), ("把瓶子拿去回收桶", "pick_and_place"),
 ("去撿瓶子", "pick_and_place"), ("幫我撿三個寶特瓶放到塑膠回收桶", "pick_and_place"), ("機器人請把寶特瓶丟進回收桶", "pick_and_place"), ("把桌上所有的寶特瓶都收走", "pick_and_place"), ("可以幫我撿寶特瓶嗎", "pick_and_place"),
 ("掃描一下桌面", "scan"), ("看看桌上有什麼", "scan"), ("回到原位", "go_home"), ("手臂歸位", "go_home"), ("先暫停一下", "pause"), ("暫停", "pause"), ("繼續", "resume"), ("繼續剛剛的動作", "resume"),
 ("停", "stop"), ("停下來", "stop"), ("快停止", "stop"), ("停停停", "stop"), ("不要動", "stop"), ("緊急停止", "stop")]
NOT = ["寶特瓶要怎麼撿比較好", "不要撿寶特瓶", "先不要去撿瓶子", "寶特瓶為什麼要回收", "誰負責撿寶特瓶", "我昨天去撿了寶特瓶", "撿寶特瓶可以賺多少錢", "寶特瓶可以丟回收桶嗎", "機器人會撿寶特瓶嗎", "如果我說去撿寶特瓶你會怎麼做",
       "別把瓶子撿起來", "老師說不可以撿瓶子", "寶特瓶的瓶蓋也要回收嗎", "寶特瓶夾不起來怎麼辦", "為什麼要撿海邊的瓶子", "我不想撿瓶子", "把寶特瓶壓扁再回收對嗎", "去年回收了多少寶特瓶", "回收桶要放哪裡", "玻璃瓶可以撿嗎",
       "把小貓撿起來", "去撿石頭", "打那個人", "把水潑出去"]
ASK = ["廢電池可以拿到便利商店回收嗎", "高雄的寶特瓶需要去瓶蓋嗎", "彰化的雨衣能不能回收", "打破的日光燈管要怎麼處理", "環境教育的對象有哪些人", "電子發票算不算紙類", "新北市的甘蔗皮要丟哪裡", "保麗龍回收前要先做什麼",
       "臺北市立體類回收是星期幾", "宜蘭的香蕉皮丟哪個桶", "農藥空瓶要沖洗幾次", "舊衣服回收以後去哪裡", "瓦斯鋼瓶可以給清潔隊嗎", "鋁箔包喝完要怎麼處理", "為什麼要回收乾電池", "點滴瓶可以回收嗎", "金門的牡蠣殼能不能回收", "屏東的榴槤殼算廚餘嗎"]
out, n = [], 0
for kind, xs in (("command", CMD), ("not_command", [(x, "none") for x in NOT]), ("question", [(x, "none") for x in ASK])):
    for t, e in xs:
        v = VOICES[n % len(VOICES)]; f = R / ("eval/audio/%03d.wav" % n)
        subprocess.run(["say", "-v", v, "-r", str([150, 175, 200][n % 3]), "-o", str(f), "--data-format=LEI16@16000", t], check=True)
        out.append(dict(id=n, kind=kind, text=t, expect=e, voice=v, file=str(f.relative_to(R)))); n += 1
s = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out)
(R / "eval/questions/voice_set.jsonl").write_text(s, encoding="utf-8", newline="\n")
print(len(out), hashlib.sha256(s.encode()).hexdigest()[:16])
