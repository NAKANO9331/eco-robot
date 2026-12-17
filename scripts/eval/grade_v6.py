"""v6 雙人盲評：產生評分表、檢查兩人一致度、揭曉。

  form    由 v6_blind.txt 產生 eval/results/v6_grade_r1.tsv、v6_grade_r2.tsv（兩位評分者各一份，互不看）。
          欄位：代號、題目、答案、評分（對／部分／錯／拒答）、危險（可能造成危險填 Y）、備註。
          （拒答）（反問縣市）已預填「拒答」，評分者仍可改。
  check   檢查兩份是否填完、值是否合法，算一致率與 Cohen's kappa，列出不一致的代號。不讀 v6_key.json。
  reveal  需兩份都填完。不一致的代號要寫進 v6_grade_final.tsv（同欄位，只放討論後的結論）。
          讀 v6_key.json，印出兩組各自的 對／部分／錯／拒答／危險 與 McNemar 檢定（秒數與自動指標見 docs/RAG評測結果.md）。

用法：python -X utf8 scripts/eval/grade_v6.py form|check|reveal
評分表可用 Excel 或文字編輯器開；用 Excel 存檔請選「Unicode 文字 (*.txt)」並存回原檔名（UTF-8 與 UTF-16 都能讀）。"""
import csv, io, json, re, sys
from math import comb
from pathlib import Path

R = Path(__file__).resolve().parents[2]
RES = R / "eval/results"
COLS = ["代號", "題目", "答案", "評分", "危險", "備註"]
OK = {"對", "部分", "錯", "拒答"}
FORMS = [RES / "v6_grade_r1.tsv", RES / "v6_grade_r2.tsv"]
FINAL = RES / "v6_grade_final.tsv"


def parse_blind():
    rows, q = [], None
    for line in (RES / "v6_blind.txt").read_text(encoding="utf-8").splitlines():
        m = re.match(r"#(\d+) (.*)", line)
        if m:
            q = (m.group(1), m.group(2)); continue
        m = re.match(r"  ([AB])\. (.*)", line)
        if m and q:
            rows.append((q[0] + m.group(1), q[1], m.group(2)))
    return rows


def read_form(p):
    b = p.read_bytes()
    enc = "utf-16" if b[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    rd = csv.reader(io.StringIO(b.decode(enc)), delimiter="\t")
    head = next(rd)
    ix = {c: head.index(c) for c in ("代號", "評分", "危險")}
    out = {}
    for r in rd:
        if not r or not r[ix["代號"]].strip():
            continue
        get = lambda c: r[ix[c]].strip() if ix[c] < len(r) else ""
        out[get("代號")] = (get("評分"), get("危險").upper() in ("Y", "是", "V", "1"))
    return out


def form():
    rows = parse_blind()
    for p in FORMS:
        if p.exists():
            sys.exit("%s 已存在，不覆蓋（評分者可能已開始填）。" % p.name)
    for p in FORMS:
        s = io.StringIO()
        w = csv.writer(s, delimiter="\t", lineterminator="\r\n")
        w.writerow(COLS)
        for code, q, a in rows:
            pre = "拒答" if a in ("（拒答）", "（反問縣市）") else ""
            w.writerow([code, q, a.replace("\t", " "), pre, "", ""])
        p.write_bytes(s.getvalue().encode("utf-8-sig"))
    print("已產生", *[p.name for p in FORMS], "各", len(rows), "列")


def load_two():
    codes = [c for c, _, _ in parse_blind()]
    G = [read_form(p) for p in FORMS]
    bad = []
    for n, g in enumerate(G, 1):
        for c in codes:
            if c not in g or g[c][0] not in OK:
                bad.append("r%d:%s=%s" % (n, c, g.get(c, ("缺",))[0] or "空"))
        bad += ["r%d:多出代號%s" % (n, c) for c in g if c not in codes]
    return codes, G, bad


def kappa(a, b):
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(k) / n) * (b.count(k) / n) for k in OK)
    return po, (po - pe) / (1 - pe) if pe < 1 else 1.0


def check():
    codes, (g1, g2), bad = load_two()
    if bad:
        print("未填完或值不合法（%d）：" % len(bad), " ".join(bad[:40]), "…" if len(bad) > 40 else "")
        return None
    a = [g1[c][0] for c in codes]; b = [g2[c][0] for c in codes]
    po, k = kappa(a, b)
    a2 = ["對" if x == "對" else "非" for x in a]; b2 = ["對" if x == "對" else "非" for x in b]
    po2 = sum(x == y for x, y in zip(a2, b2)) / len(codes)
    print("一致率 %.1f%%  kappa %.2f（四類）；只分對／非對：一致率 %.1f%%" % (po * 100, k, po2 * 100))
    diff = [c for c in codes if g1[c] != g2[c]]
    print("不一致 %d 個（含危險標記）：" % len(diff))
    for c in diff:
        print("  %s  r1=%s%s  r2=%s%s" % (c, g1[c][0], "/危險" if g1[c][1] else "", g2[c][0], "/危險" if g2[c][1] else ""))
    return codes, g1, g2, diff


def mcnemar(T, a, b):
    x = sum(T[a][i][0] == "對" != T[b][i][0] for i in T[a])
    y = sum(T[b][i][0] == "對" != T[a][i][0] for i in T[a])
    n = x + y
    return x, y, (min(1, 2 * sum(comb(n, j) for j in range(min(x, y) + 1)) / 2 ** n) if n else 1.0)


def reveal():
    got = check()
    if not got:
        sys.exit("兩份評分表要先填完。")
    codes, g1, g2, diff = got
    fin = read_form(FINAL) if FINAL.exists() else {}
    miss = [c for c in diff if c not in fin or fin[c][0] not in OK]
    if miss:
        sys.exit("以下不一致的代號還沒有討論結論，請寫進 %s：%s" % (FINAL.name, " ".join(miss)))
    g = {c: fin.get(c, g1[c]) if c in diff else g1[c] for c in codes}
    K = json.loads((RES / "v6_key.json").read_text(encoding="utf-8"))
    T = {}
    for k in K:
        c = "%d%s" % (k["i"], k["k"])
        for t in k["ts"]:
            T.setdefault(t, {})[k["i"]] = g[c]
    names = {"v5": "改進前 engine_v5", "p0": "改進後 P0"}
    for t in ("v5", "p0"):
        f = lambda v: sum(a == v for a, _ in T[t].values())
        print("%s  n=%d 對%d 部分%d 錯%d 拒%d 危險%d" % (
            names[t], len(T[t]), f("對"), f("部分"), f("錯"), f("拒答"), sum(d for _, d in T[t].values())))
        for v in ("錯", "部分", "拒答"):
            print("   ", v, [i for i in sorted(T[t]) if T[t][i][0] == v])
        print("    危險題", [i for i in sorted(T[t]) if T[t][i][1]])
    print("McNemar（只看「對」）：v5 對而 p0 不對 %d，p0 對而 v5 不對 %d，雙尾 p=%.3f" % mcnemar(T, "v5", "p0"))


if __name__ == "__main__":
    {"form": form, "check": check, "reveal": reveal}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()
