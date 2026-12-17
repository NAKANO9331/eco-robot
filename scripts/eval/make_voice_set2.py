"""語音測試集 v2：新句子、只用美佳（自然語音）、三種語速。在調整同音字與提示詞之前凍結。
已在 Mac 上產生並凍結（eval/audio2/、voice_set2.jsonl），Windows 不重跑：重跑會換成別的語音、改掉凍結的題目。
要在 Windows 產生新的語音題，另寫腳本用 eco_robot/voice/tts.py 的 to_wav，輸出到新資料夾。"""
import hashlib, json, subprocess, sys
if sys.platform != "darwin":
    raise SystemExit("這個腳本只能在 Mac 上跑（用 say 指令）；語音題已凍結，不需要重跑。")
from pathlib import Path
R = Path(__file__).resolve().parents[2]
(R / "eval/audio2").mkdir(exist_ok=True)
C = [("幫忙撿一下寶特瓶", "pick_and_place"), ("請去把那個寶特瓶撿起來", "pick_and_place"), ("麻煩幫我撿桌上的瓶子", "pick_and_place"), ("去撿四個寶特瓶", "pick_and_place"), ("把塑膠瓶夾到回收桶", "pick_and_place"), ("請你撿寶特瓶", "pick_and_place"),
     ("機器人去撿寶特瓶", "pick_and_place"), ("幫我把瓶子都放進回收桶", "pick_and_place"), ("能不能幫我撿瓶子", "pick_and_place"), ("把寶特瓶拿起來", "pick_and_place"), ("檢查一下桌面", "scan"), ("請掃描桌上", "scan"), ("請回到原位", "go_home"), ("請歸位", "go_home"),
     ("請暫停", "pause"), ("先暫停", "pause"), ("請繼續", "resume"), ("繼續動作", "resume"), ("停止", "stop"), ("快停下來", "stop"), ("馬上停止", "stop"), ("別動", "stop"), ("停停", "stop"), ("趕快停下", "stop")]
N = ["請不要撿瓶子", "還不要撿寶特瓶", "千萬別撿那個瓶子", "撿寶特瓶有什麼好處", "怎麼教機器人撿瓶子", "他剛剛撿了瓶子", "要是掉了就去撿寶特瓶", "為什麼不撿寶特瓶", "幾歲可以去撿寶特瓶", "我們學校會撿寶特瓶", "請問寶特瓶要不要撿", "你可以撿寶特瓶嗎還是不行", "請說明怎麼撿寶特瓶",
     "幫我撿錢包", "把杯子拿起來", "去撿玻璃瓶", "請把手放進回收桶", "請檢查寶特瓶的材質", "幫我剪寶特瓶", "請減少使用寶特瓶", "幫我把寶特瓶的標籤撕掉", "請介紹寶特瓶", "停車場有回收桶嗎", "停電的時候垃圾車會來嗎"]
Q = ["點滴瓶算不算資源回收", "新竹市的床墊要怎麼處理", "高雄的鏡子可不可以回收", "廚餘回收以後變成什麼", "塑膠蛋盒可以給清潔隊嗎", "臺東的金紙灰可以直接丟嗎", "臺南買冰箱舊的可以免費收嗎", "彰化的便利貼屬於哪一類", "什麼樣的塑膠袋能回收", "宜蘭的蛋殼要放哪個桶", "嘉義市的玻璃瓶分幾種顏色", "舊電視要怎麼回收", "環境教育是什麼意思", "用過的食用油怎麼處理", "行動電源壞掉了怎麼辦", "紙杯能不能回收", "苗栗的廚餘分幾類", "基隆的棉被可以回收嗎"]
out = []
for kind, xs in (("command", C), ("not_command", [(x, "none") for x in N]), ("question", [(x, "none") for x in Q])):
    for t, e in xs:
        n = len(out); f = R / ("eval/audio2/%03d.wav" % n)
        subprocess.run(["say", "-v", "Meijia", "-r", str([150, 180, 210][n % 3]), "-o", str(f), "--data-format=LEI16@16000", t], check=True)
        out.append(dict(id=n, kind=kind, text=t, expect=e, voice="Meijia", file=str(f.relative_to(R))))
s = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out)
(R / "eval/questions/voice_set2.jsonl").write_text(s, encoding="utf-8", newline="\n"); print(len(out), hashlib.sha256(s.encode()).hexdigest()[:16])
