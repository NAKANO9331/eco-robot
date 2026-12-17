from eco_robot.paths import ROOT as R
import json, re, sys, time
from pathlib import Path
import numpy as np, soundfile as sf
from eco_robot.voice import asr
from eco_robot.voice import commands
Q = [json.loads(l) for l in open(R / ("eval/questions/%s.jsonl" % (sys.argv[1] if len(sys.argv) > 1 else "voice_set")), encoding="utf-8")]
n = lambda s: re.sub(r"[^\w]", "", s).replace("台", "臺").translate(str.maketrans("0123456789", "零一二三四五六七八九"))


def ed(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]


rng = np.random.default_rng(0)
for name, snr in (("乾淨", None), ("雜訊 SNR 10dB", 10), ("雜訊 SNR 5dB", 5)):
    e = c = 0; bad = []; T = []; ok = {}
    for x in Q:
        a, _ = sf.read(R / x["file"], dtype="float32")
        if snr is not None:
            a = a + rng.normal(0, np.sqrt(np.mean(a ** 2) / 10 ** (snr / 10)), len(a)).astype("float32")
        t = time.time(); h = asr.transcribe(a); T.append(time.time() - t)
        e += ed(n(x["text"]), n(h)); c += len(n(x["text"]))
        p = commands.parse(h)["intent"]; p = "none" if p == "unsupported" else p
        k = ok.setdefault(x["kind"], [0, 0]); k[0] += p == x["expect"]; k[1] += 1
        if p != x["expect"] or n(h) != n(x["text"]):
            bad.append((x["kind"], x["text"], h, "" if p == x["expect"] else "→%s" % p))
        x["hyp_" + name] = h
    T = sorted(T[1:])
    print("%s CER %.1f%% 意圖 %s 時間中位 %.2f 最大 %.2f" % (name, 100 * e / c, ok, T[len(T) // 2], T[-1]))
    for b in bad:
        print("  ", *b)
    if snr is None:
        txt = {k: [sum((lambda i: "none" if i == "unsupported" else i)(commands.parse(x["text"])["intent"]) == x["expect"] for x in Q if x["kind"] == k), sum(x["kind"] == k for x in Q)] for k in ok}
        print("  （文字直接輸入，不經語音）", txt)
