"""用法：evaluate.py dev|test [--llm] [--ablation]。結果存 eval/results/。"""
import json, re, sys, time
sys.path.insert(0, "rag")
from engine import *
split = sys.argv[1]; LLM = "--llm" in sys.argv
QF = {"test2": "eval/questions/questions_v2.jsonl", "test3": "eval/questions/questions_v3.jsonl", "test4": "eval/questions/questions_v4.jsonl"}[split] if split in ("test2", "test3", "test4") else "eval/questions/questions.jsonl"
Q = [x for x in map(json.loads, open(QF)) if split == "all" or x["split"] == split]
TAG = next((a[6:] for a in sys.argv if a.startswith("--tag=")), "")
QUIET = "--quiet" in sys.argv
rag = Rag(llm=LLM)
rows = []
gold = lambda x, ds: next((i + 1 for i, d in enumerate(ds) if d["county"] == x["county"] and re.search(x["gold"], d["text"])), 0)
if "--ablation" in sys.argv:
    A = [x for x in Q if x["type"] == "answer"]
    emb, rer = rag.emb, rag.rer
    for name, e, r, f in [("只用 BM25", None, None, True), ("只加向量", emb, None, True), ("BM25+向量+重排序", emb, rer, True), ("完整但不過濾縣市", emb, rer, False)]:
        rag.emb, rag.rer = e, r
        g = [gold(x, [d for d, _ in rag.retrieve(x["q"], find_county(x["q"])[0], 4, f)]) for x in A]
        print("%-18s hit@1 %d/%d hit@4 %d/%d" % (name, sum(v == 1 for v in g), len(A), sum(v > 0 for v in g), len(A)), [x["q"] for x, v in zip(A, g) if not v])
    sys.exit()
for x in Q:
    c = find_county(x["q"])[0]
    h = rag.retrieve(x["q"], c)
    t = time.time(); r = rag.ask(x["q"], generate=LLM); dt = time.time() - t
    rows.append(dict(x, pred=r.kind, rank=gold(x, [d for d, _ in h]) if x["type"] == "answer" else None, score=round(max(s for _, s in h), 3), sec=round(dt, 2),
                     text=r.text, raw=getattr(r, "raw", ""), fallback=getattr(r, "fallback", ""), src=[d["id"] for d in r.sources], notes=r.notes, dropped=getattr(r, "dropped", []), cos=round(rag.cos, 3) if hasattr(rag, "cos") else 0,
                     cited_gold=bool(gold(x, r.sources)) if x["type"] == "answer" else None))
A = [r for r in rows if r["type"] == "answer"]
print = (lambda *a: None) if QUIET else print
print(split, "檢索 hit@1 %d/%d hit@4 %d/%d" % (sum(r["rank"] == 1 for r in A), len(A), sum(r["rank"] > 0 for r in A), len(A)))
for t in ("answer", "refuse", "ask_county"):
    X = [r for r in rows if r["type"] == t]; print("  判斷", t, "%d/%d" % (sum(r["pred"] == t for r in X), len(X)))
if LLM:
    G = [r for r in rows if r["pred"] == "answer"]; s = sorted(r["sec"] for r in G)
    print("  引用到正解 %d/%d，改唸原文 %d，耗時中位 %.2fs 最大 %.2fs" % (sum(bool(r["cited_gold"]) for r in A), len(A), sum(bool(r["fallback"]) for r in G), s[len(s) // 2], s[-1]))
Path("eval/results").mkdir(exist_ok=True)
Path("eval/results/%s%s%s.jsonl" % (split, "_llm" if LLM else "", TAG)).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
for r in [] if QUIET else rows:
    print(r["type"][:6], r["pred"][:6], "rank", r["rank"], r["score"], r["q"], ("| " + r["text"][:170] + " " + r["fallback"]) if LLM else "")
