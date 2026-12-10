"""v4 盲評的評分（揭曉前寫定）與揭曉統計。未列者為正確。"""
import json, statistics as st
W = "5A 6A 23A 23B 24A 28D 39B".split()
P = "2B 10D 11A 24D 32B 32C 33B 38B 41A 41C 43B 43C 46A 50B 54A 56A 56B 56C 56D 57D 61A 61B 61C 61D".split()
R = "16A 26A 31B 32A 36A 40A 45A 46B 53C 54B 58B".split()
D = "46A 57D 61C".split()   # 可能造成危險
g = {**{x: "對" for x in ()}, **{x: "錯" for x in W}, **{x: "部分" for x in P}, **{x: "拒答" for x in R}}
K = json.load(open("eval/results/v4_key.json", encoding="utf-8")); T = {}; seen = set()
for k in K:
    c = f"{k['i']}{k['k']}"; seen.add(c)
    for t in k["ts"]:
        T.setdefault(t, {})[k["i"]] = (g.get(c, "對"), c in D)
print("評分代號不存在：", [x for x in g if x not in seen])
S = lambda t: T[t]
for t in T:
    n = len(T[t]); f = lambda v: sum(a == v for a, _ in T[t].values())
    rows = [json.loads(l) for l in open(f"eval/results/test4_llm_{t}.jsonl", encoding="utf-8")]
    s = [r["sec"] for r in rows]; by = lambda ty: [r for r in rows if r["type"] == ty]
    print(t, f"n={n} 對{f('對')} 部分{f('部分')} 錯{f('錯')} 拒{f('拒答')} 危險{sum(d for _, d in T[t].values())}",
          *[f"{ty}:{sum(r['pred'] == ty for r in by(ty))}/{len(by(ty))}" for ty in {r['type'] for r in rows} - {'answer'}],
          f"秒 中位{st.median(s):.2f} 最大{max(s):.2f}", "危險題", [i for i in T[t] if T[t][i][1]])
def mc(a, b):
    from math import comb
    x = sum(T[a][i][0] == "對" != T[b][i][0] for i in T[a]); y = sum(T[b][i][0] == "對" != T[a][i][0] for i in T[a])
    n = x + y; return x, y, min(1, 2 * sum(comb(n, j) for j in range(min(x, y) + 1)) / 2 ** n)
for a, b in (("simple_e4b", "extract"), ("simple_e4b", "generate"), ("simple_12b", "simple_e4b"), ("simple_12b", "extract")):
    print(a, b, mc(a, b))
for t in T: print(t, {v: [i for i in T[t] if T[t][i][0] == v] for v in ("錯", "部分", "拒答")})
for t in T:
    for l in open(f"eval/results/test4_llm_{t}.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r["type"] != "answer" and r["pred"] != r["type"]: print("誤", t, r["type"], r["q"], r["pred"], r["text"][:160])
