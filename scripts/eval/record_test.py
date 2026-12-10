"""錄真人測試集：照著唸，錄音存在 eval/audio_human/（不上傳）。錄未成年人前須先取得同意。
用法：python scripts/eval/record_test.py <代號> [--n 40]；完成後 python scripts/eval/voice_evaluate.py human_<代號>"""
from eco_robot.paths import ROOT as R
import argparse, json, sys
from pathlib import Path
import soundfile as sf
from eco_robot.voice.chat import record
ap = argparse.ArgumentParser(); ap.add_argument("who"); ap.add_argument("--n", type=int, default=66); ap.add_argument("--device", type=int)
a = ap.parse_args(); assert a.who.isalnum(), "代號只用英數字，不要用姓名"
D = R / "eval/audio_human" / a.who; D.mkdir(parents=True, exist_ok=True); out = []
Q = [json.loads(l) for l in open(R / "eval/questions/voice_set2.jsonl", encoding="utf-8")]
K = {k: [x for x in Q if x["kind"] == k] for k in ("command", "not_command", "question")}
pick = []  # 三類輪流取，並在各類內均勻分散，才測得到問答與非指令
m = max(1, a.n // 3)
for i in range(m):
    for k in K:
        pick.append(K[k][min(len(K[k]) - 1, i * len(K[k]) // m)])
print("共 %d 句。用平常說話的音量與速度，距離麥克風約 30–50 公分。" % len(pick))
for j, x in enumerate(pick, 1):
    input("\n[%d/%d] 請唸：%s\n（按 Enter 開始，唸完再按 Enter）" % (j, len(pick), x["text"]))
    f = D / ("%03d.wav" % x["id"])
    while True:
        y = record(a.device); rms = float((y ** 2).mean() ** .5) if len(y) else 0
        if len(y) > 4000 and rms > 0.001:
            break
        input("   沒收到聲音（音量 %.4f）。請確認終端機有麥克風權限，按 Enter 重錄" % rms)
    sf.write(f, y, 16000)
    print("   完成：%.1f 秒，音量 %.3f%s" % (len(y) / 16000, rms, "（偏小，可靠近一點）" if rms < 0.01 else ""))
    out.append(dict(x, voice=a.who, file=str(f.relative_to(R))))
    (R / ("eval/questions/human_%s.jsonl" % a.who)).write_text("".join(json.dumps(y, ensure_ascii=False) + "\n" for y in out), encoding="utf-8", newline="\n")

print("\n完成，錄音在 %s。回到對話告訴我錄好了。" % D.relative_to(R))
