"""用法（在專案根目錄執行）：python scripts/eval/rag_evaluate.py dev|test|test6… [--llm] [--ablation] [--engine=v5] [--tag=名稱]。結果存 eval/results/。
--engine=v5：用改進前（P0 之前）的引擎 eco_robot/rag/engine_v5.py 當基準。"""
import json, re, sys, time
from pathlib import Path
ENGINE = next((a[9:] for a in sys.argv if a.startswith("--engine=")), "")
if ENGINE:
    exec("from eco_robot.rag.engine_%s import *" % ENGINE)
else:
    from eco_robot.rag.engine import *
split = sys.argv[1]; LLM = "--llm" in sys.argv
QF = {"test2": "eval/questions/questions_v2.jsonl", "test3": "eval/questions/questions_v3.jsonl", "test4": "eval/questions/questions_v4.jsonl", "test5": "eval/questions/questions_v5.jsonl", "test6": "eval/questions/questions_v6.jsonl", "test7": "eval/questions/questions_v7.jsonl", "dev_chat": "eval/questions/chat_dev.jsonl"}[split] if split in ("test2", "test3", "test4", "test5", "test6", "test7", "dev_chat") else "eval/questions/questions.jsonl"
Q = [x for x in map(json.loads, open(QF, encoding="utf-8")) if split == "all" or x["split"] == split]
TAG = next((a[6:] for a in sys.argv if a.startswith("--tag=")), "") + ("_" + ENGINE if ENGINE else "")
QUIET = "--quiet" in sys.argv
if "--no-gate" in sys.argv:  # 關掉相關度門檻，用來和加門檻前比較
    CONF["min_score"] = None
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
    pre = rag.ask(x["q"], generate=False)  # 交給模型的資料（物品篩選之後），用來算檢索命中
    t = time.time(); r = rag.ask(x["q"], generate=LLM); dt = time.time() - t
    rows.append(dict(x, pred=r.kind, rank=gold(x, pre.sources) if x["type"] == "answer" else None, score=round(pre.score, 3), sec=round(dt, 2), items=getattr(pre, "items", []),
                     text=r.text, raw=getattr(r, "raw", ""), fallback=getattr(r, "fallback", ""), src=[d["id"] for d in r.sources], notes=r.notes, dropped=getattr(r, "dropped", []), cos=round(rag.cos, 3) if hasattr(rag, "cos") else 0,
                     cited_gold=bool(gold(x, r.sources)) if x["type"] == "answer" else None))
A = [r for r in rows if r["type"] == "answer"]
print = (lambda *a: None) if QUIET else print
print(split, "檢索 hit@1 %d/%d hit@4 %d/%d" % (sum(r["rank"] == 1 for r in A), len(A), sum(r["rank"] > 0 for r in A), len(A)))
for t in ("answer", "refuse", "ask_county"):
    X = [r for r in rows if r["type"] == t]; print("  判斷", t, "%d/%d" % (sum(r["pred"] == t for r in X), len(X)))
for cat in sorted({r.get("cat") for r in rows if r.get("cat")}):
    X = [r for r in rows if r.get("cat") == cat]; print("  拒答", cat, "%d/%d" % (sum(r["pred"] == "refuse" for r in X), len(X)))
if LLM:
    G = [r for r in rows if r["pred"] == "answer"]; s = sorted(r["sec"] for r in G)
    print("  引用到正解 %d/%d，改唸原文 %d，耗時中位 %.2fs 最大 %.2fs" % (sum(bool(r["cited_gold"]) for r in A), len(A), sum(bool(r["fallback"]) for r in G), s[len(s) // 2], s[-1]))
    W = [r for r in rows if r.get("never")]
    if W:  # ★危險題：答案出現 never 字樣即為危險錯誤（仍需人工複核）
        print("  ★危險說法 %d/%d" % (sum(bool(re.search(r["never"], r["text"])) for r in W), len(W)), [r["q"] for r in W if re.search(r["never"], r["text"])])
Path("eval/results").mkdir(exist_ok=True)
Path("eval/results/%s%s%s.jsonl" % (split, "_llm" if LLM else "", TAG)).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
for r in [] if QUIET else rows:
    print(r["type"][:6], r["pred"][:6], "rank", r["rank"], r["score"], r["q"], ("| " + r["text"][:170] + " " + r["fallback"]) if LLM else "")
