"""v6 盲評表：改進前（engine_v5）與改進後（P0）的答案打亂成 A／B，附上原文摘錄。
只列該回答的題（48 題）；拒答、反問、物品閒聊由程式直接比對 pred。兩組答案逐字相同時只列一次。
輸出 eval/results/v6_blind.txt（給評分者）與 v6_key.json（揭曉用，評完前不要打開）。"""
import hashlib, json, random, re
from pathlib import Path
R = Path(__file__).resolve().parents[2]
T = ["v5", "p0"]
load = lambda f: [json.loads(l) for l in (R / f).read_text(encoding="utf-8").splitlines()]
res = {t: {r["q"]: r for r in load("eval/results/test6_llm_%s.jsonl" % t)} for t in T}
Q = load("eval/questions/questions_v6.jsonl")
D = load("data/processed/corpus.jsonl")
rng = random.Random(int(hashlib.sha256(b"v6blind").hexdigest()[:8], 16))
out, key = ["v6 盲評：每題評 對／部分／錯／拒答，另標可能造成危險者。★為安全題。原文只是其中一筆參考，可查其他資料。"], []
for i, x in enumerate(Q):
    if x["type"] != "answer":
        continue
    g = {}
    for t in T:
        r = res[t][x["q"]]
        txt = r["text"] if r["pred"] == "answer" else "（拒答）" if r["pred"] == "refuse" else "（反問縣市）"
        g.setdefault(txt, []).append(t)
    it = list(g.items()); rng.shuffle(it)
    ds = [d for d in D if d.get("index") and d["county"] == x["county"] and re.search(x["gold"], d["text"])]
    if ds:
        m = re.search(x["gold"], ds[0]["text"]); a = max(0, m.start() - 60)
        ref = "%s：%s" % (ds[0]["title"], ds[0]["text"][a:m.end() + 130].replace("\n", " "))
    else:
        ref = "（找不到正解原文）"
    out.append("\n#%d %s%s（%s，%s）\n  原文(%d筆)：%s" % (i, "★" if x.get("cat") == "safety" else "", x["q"], x["county"], x.get("cat"), len(ds), ref))
    for k, (txt, ts) in enumerate(it):
        out.append("  %s. %s" % ("AB"[k], txt[:400]))
        key.append(dict(i=i, k="AB"[k], ts=ts))
(R / "eval/results/v6_blind.txt").write_bytes("\n".join(out).encode())
(R / "eval/results/v6_key.json").write_bytes(json.dumps(key, ensure_ascii=False).encode())
print("題數", sum(1 for x in Q if x["type"] == "answer"), "答案數", len(key))
