"""用真人錄音模擬連續說話，測免按鍵收音的切句。用法：.venv-rag/bin/python voice/test_listen.py A01"""
import json, re, sys
from pathlib import Path
R = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(R / "voice"))
import numpy as np, soundfile as sf, asr
from listen import Segmenter, FRAME
who = sys.argv[1] if len(sys.argv) > 1 else "A01"
Q = [json.loads(l) for l in open(R / f"eval/questions/human_{who}.jsonl")]
n = lambda s: re.sub(r"[^\w]", "", s).replace("台", "臺")
rng = np.random.default_rng(0)


def run(name, noise):
    bg = lambda s: rng.normal(0, noise, int(16000 * s)).astype("float32")
    parts = [bg(2.0)]
    for x in Q:
        a, _ = sf.read(R / x["file"], dtype="float32")
        parts += [a + rng.normal(0, noise, len(a)).astype("float32"), bg(1.5)]
    parts.append(bg(10.0))  # 最後 10 秒沒人說話，不該觸發
    s = np.concatenate(parts); seg = Segmenter(); outs = []
    for i in range(0, len(s) - FRAME, FRAME):
        o = seg.feed(s[i:i + FRAME])
        if o is not None:
            outs.append(o)
    hyp = [asr.transcribe(o) for o in outs]
    ok = sum(n(h) == n(x["text"]) or (n(x["text"]) in n(h)) for h, x in zip(hyp, Q)) if len(hyp) == len(Q) else 0
    print(f"{name}：切出 {len(outs)} 句（應為 {len(Q)}），辨識與原句相同 {ok}/{len(Q)}")
    if len(hyp) != len(Q):
        for i, h in enumerate(hyp):
            print("  ", i, h, "|", Q[i]["text"] if i < len(Q) else "（多出）")
    else:
        # 同樣噪音、整段錄音直接辨識（不經自動切句）作對照，分辨是切句還是辨識的問題
        rng2 = np.random.default_rng(1)
        for h, x in zip(hyp, Q):
            if not (n(h) == n(x["text"]) or n(x["text"]) in n(h)):
                a, _ = sf.read(R / x["file"], dtype="float32")
                whole = asr.transcribe(a + rng2.normal(0, noise, len(a)).astype("float32"))
                print("   錯：", x["text"], "| 自動切句：", h, "| 整段：", whole)


asr.transcribe(np.zeros(16000, "float32") + 0.01)
for name, noise in (("安靜（噪音 0.002）", 0.002), ("背景噪音 0.01（約 SNR 10 dB）", 0.01), ("背景噪音 0.017（約 SNR 5 dB）", 0.017)):
    run(name, noise)
