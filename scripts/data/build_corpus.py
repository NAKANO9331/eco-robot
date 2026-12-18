"""local/data/raw → local/data/processed/corpus.jsonl（RAG 用語料）與 local/data/processed/skipped.json。

每筆欄位：id, text, title, source_id, source_url, agency, county, kind, license, published,
status（現行／未施行／部分未施行／歷史資料）, audience（general／business）, needs_review, review_reason, index
index=False 的資料保留但預設不進檢索。
"""
from eco_robot.paths import DATA, ROOT
import csv, html, io, json, re
from collections import Counter
from pathlib import Path
import logging
import pdfplumber

logging.getLogger("pdfminer").setLevel(logging.ERROR)

M = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
out, skipped = [], []
clean = lambda s: re.sub(r"[ \t　]+", " ", s).strip()
BUSINESS = {"受補貼機構", "回收處理業者", "責任業者", "再生資源管制", "管制聯單問題", "廢車e化回收"}


def text_of(s, cells=False):
    s = s or ""
    if cells:  # 常見問答的表格：同一列的格子用「：」接起來（「暖暖包（試辦）：臺中市」），不然一格一行，模型看不出哪個縣市對哪個項目
        s = re.sub(r"(?is)</t[dh]>\s*(?=<t[dh][\s>])", "：", s)
    s = re.sub(r"(?i)<br\s*/?>|</p>|</li>|</tr>|</div>", "\n", s)
    s = html.unescape(re.sub(r"<[^>]+>", "", s)).replace("\r", "")
    out = "\n".join(x for x in (clean(l) for l in s.split("\n")) if x)
    return re.sub(r"\n：", "：", out) if cells else out   # 格子裡的 <p> 會在「：」前多斷一行


def add(sid, key, title, text, **kw):
    m = M[sid]
    reasons = [r for r in kw.pop("reasons", []) if r]
    d = dict(id="%s:%s" % (sid, key), text=text, title=title, source_id=sid, source_url=kw.pop("url", m["url"]),
             agency=m["agency"], county=m["county"], kind=m["kind"], license=m["license"],
             published=kw.pop("published", m.get("published", "")), status=kw.pop("status", "現行"),
             audience=kw.pop("audience", "general"), needs_review=bool(reasons), review_reason="；".join(reasons))
    d["index"] = kw.pop("index", d["audience"] == "general" and d["status"] in ("現行", "部分未施行"))
    assert not kw, kw
    out.append(d)


def skip(sid, key, why):
    skipped.append({"id": "%s:%s" % (sid, key), "why": why})


# ---- 法規：一條一筆 ----
FUTURE = {"law_O0050001": {"未施行": r"39(-[1-5])?", "部分未施行": r"46|52|53"},
          "law_O0050049": {"未施行": r"14", "部分未施行": r"38"}}
for sid in ("law_O0120001", "law_O0050001", "law_O0050049"):
    s = (ROOT / M[sid]["file"]).read_text(errors="ignore", encoding="utf-8")
    plain = text_of(s)
    d = re.search(r"修正日期：\s*民國 (\d+) 年 (\d+) 月 (\d+) 日", re.sub(r"\s+", " ", plain))
    pub = "%d-%s-%s" % (int(d[1]) + 1911, d[2], d[3])
    law, chapter, n = M[sid]["title"], "", 0
    has_note = "部分或全部條文尚未生效" in plain
    assert has_note == (sid in FUTURE), "生效註記與程式設定不一致，請人工檢查：" + sid
    for m in re.finditer(r'(?s)<div class="h3 char-2">(.*?)</div>|name="([\d-]+)">第[^<]*</a></div><div class="col-data"><div class="law-article">(.*?)</div></div>', s):
        if m[1] is not None:
            chapter = re.sub(r"\s+", "", text_of(m[1])); continue
        no, body = m[2], text_of(m[3])
        n += 1
        if re.fullmatch(r"[（(]刪除[）)]", body):
            skip(sid, no, "條文已刪除"); continue
        st = next((k for k, p in FUTURE.get(sid, {}).items() if re.fullmatch(p, no)), "現行")
        add(sid, no, "%s 第 %s 條" % (law, no), "%s（%s）第 %s 條\n%s" % (law, chapter, no, body), published=pub, status=st,
            reasons=["頁面顯示新條文，施行日未到，現行條文需另查" if st == "未施行" else "部分條款尚未施行" if st != "現行" else ""],
            index=st == "現行" or st == "部分未施行")
    print(law, "條文", n, pub)

# ---- 常見問答 ----
for q in json.loads((ROOT / M["recycle_qa"]["file"]).read_text(encoding="utf-8")):
    qt, a = text_of(q["Question"]), text_of(q["Answer"], cells=True)
    a = re.sub(r"^答[:：]\s*", "", a)
    if len(a) < 5:
        skip("recycle_qa", q["QAId"], "答案為空或只有圖片"); continue
    cats = q["categories"]
    add("recycle_qa", q["QAId"], qt, "問：%s\n答：%s" % (qt, a),
        audience="business" if set(cats) & BUSINESS else "general",
        reasons=["答案含圖片，文字可能不完整" if "<img" in q["Answer"] else "",
                 "提到舊機關名稱，可能過時" if re.search(r"環保署|本署|環署", a) else "",
                 "含表格，需核對" if "<table" in q["Answer"] else ""])

# ---- 環境探索館 FAQ：只取「環境教育法相關問題」 ----
s = (ROOT / M["eeis_faq"]["file"]).read_text(errors="ignore", encoding="utf-8")
for i, b in enumerate(re.findall(r'(?s)<li class="faq-item"[^>]*>(.*?)</li>\s*(?=<li class="faq-item"|</ul>)', s)):
    if "環境教育法相關問題" not in b:
        continue
    qt = text_of(re.search(r'(?s)faq-summary__question">(.*?)</span>', b)[1])
    ans = re.search(r'(?s)<div class="faq-answer">(.*?)<p class="faq-answer__updated">', b)
    dt = re.search(r'datetime="([\d-]+)"', b)
    if not ans:
        skip("eeis_faq", i, "找不到答案區塊"); continue
    a = text_of(ans[1])
    add("eeis_faq", i, qt, "問：%s\n答：%s" % (qt, a), published=dt[1] if dt else "",
        reasons=["更新日期早於 2018" if dt and dt[1] < "2018" else "", "提到舊機關名稱，可能過時" if re.search(r"環保署|本署", a) else ""])

# ---- 排出方式 PDF：依欄位座標重組成「類別×可否回收」一列一筆 ----
def discharge():
    sid = "pdf_discharge"
    c3, c4 = [], []
    with pdfplumber.open(ROOT / M[sid]["file"]) as pdf:
        for pi, pg in enumerate(pdf.pages):
            words = pg.extract_words(keep_blank_chars=True, x_tolerance=2)
            hd = [w for w in words if "細項說明" in w["text"]][0]
            hx = [w for w in words if "交付回收注意事項" in w["text"]][0]
            if pi == 0:  # 各頁欄寬相同，用第 1 頁的格線（第 7 頁的表格線被註腳切碎）
                t = max(pg.find_tables(), key=lambda t: len(t.rows))
                xs = sorted({round(c[0]) for r in t.rows for c in r.cells if c})
                mid = max(x for x in xs if hd["x0"] < x < hx["x0"])
                left = max(x for x in xs if x < hd["x0"])
            top = min(w["bottom"] for w in words if w["text"].strip() == "收" and w["x0"] < left)
            foot = [w["top"] for w in words if w["text"].strip().startswith("註")]
            bottom = foot[0] - 1 if foot else pg.height
            for box, acc in (((left, mid), c3), ((mid, pg.width), c4)):
                txt = pg.crop((box[0], top, box[1], bottom)).extract_text() or ""
                for l in (clean(x.replace("•", "")) for x in txt.split("\n")):
                    if l and not re.fullmatch(r"\d", l):  # 去頁碼
                        acc.append(l)
    return "\n".join(c3), "\n".join(c4)


c3, c4 = discharge()
ROWS = [("廢紙類", "可回收", "1. 紙板", "1. 廢紙與紙容器"), ("廢紙類", "不可回收", "紙尿", "複合材質紙類"),
        ("廢鐵類", "可回收", "1. 鐵容器類", "1. 先行倒空容器內之殘餘物，\n清洗"), ("廢鐵類", "不可回收", "氣體鋼瓶", "1. 空瓦斯鋼瓶"),
        ("廢鋁類", "可回收", "1. 鋁容器類", "1. 先行倒空容器內之殘餘物，\n用水"), ("廢玻璃類", "可回收", "1. 玻璃容器類", "去除瓶蓋"),
        ("廢玻璃類", "不可回收", "衛浴設備", None), ("廢塑膠類", "可回收", "1. 塑膠容器類", "1. 塑膠容器、平板容器"),
        ("廢塑膠類", "不可回收", "1. 玻璃纖維", None), ("廢光碟片", "可回收", "包括 CD", "1. 卸除外包裝"),
        ("廢行動電話及其充電器", "可回收", "1. 行動電話", "1. 回收前依手機"), ("廢食用油", "可回收", "凡供應烹調", "1. 自備容器"),
        ("應回收廢棄物物品類", "可回收", "1. 乾電池", "1. 廢乾電池"), ("其他", "可回收", "1. 含汞廢棄物", "1. 含汞廢棄物")]


def split(s, marks):
    pos, p = [], 0
    for k in marks:
        if k is None:
            pos.append(None); continue
        p = s.find(k, p)
        assert p >= 0, "PDF 版面改變，找不到：" + k
        pos.append(p); p += 1
    real = [x for x in pos if x is not None] + [len(s)]
    return [s[x:real[real.index(x) + 1]].strip() if x is not None else "" for x in pos]


# 與原 PDF 逐字比對：兩欄文字＋類別欄＋表頭 必須等於全文
def check_discharge():
    with pdfplumber.open(ROOT / M["pdf_discharge"]["file"]) as pdf:
        full = Counter(c for pg in pdf.pages for c in (pg.extract_text() or "") if not c.isspace() and c != "•")
    got = Counter(c for c in c3 + c4 if not c.isspace())
    extra = got - full
    rest = full - got
    print("PDF 比對：多出 %s；未納入（應只剩標題、前言、表頭、類別欄、頁碼、註）%d 字" % (dict(extra), sum(rest.values())))
    assert not extra
    return rest


check_discharge()
joinl = lambda s: re.sub(r"\n(?!\d+\. |\(\d\)|•)", "", s)
for i, ((cat, ok, _, _), a, b) in enumerate(zip(ROWS, split(c3, [r[2] for r in ROWS]), split(c4, [r[3] for r in ROWS]))):
    t = "%s：%s\n項目：\n%s" % (cat, ok, joinl(a)) + ("\n交付回收注意事項：\n%s" % joinl(b) if b else "")
    if "*" in a:
        t += "\n（標 * 者依各縣市公告回收項目為準）"
    add("pdf_discharge", i, "一般廢棄物回收項目排出方式－%s（%s）" % (cat, ok),
        t + "\n實際排出方式依各縣市環保局、鄉鎮市公所規定為準。", reasons=["自動重組表格，需與 PDF 核對"])

# ---- 一般 PDF：依頁切，約 450 字 ----
for sid in ("pdf_items36", "pdf_guideline", "pdf_actionplan", "pdf_report114"):
    with pdfplumber.open(ROOT / M[sid]["file"]) as pdf:
        buf, start, k = "", 1, 0
        for pno, pg in enumerate(pdf.pages, 1):
            t = pg.extract_text() or ""
            if re.search(r"(\.{6}|…{3}|·{6})", t):
                skip(sid, "p%d" % pno, "目錄頁"); continue
            t = "\n".join(l for l in (clean(x) for x in t.split("\n")) if l and not re.fullmatch(r"[-–\d ]+|[IVXivx]+", l) and l != M[sid]["title"])
            for para in re.split(r"\n(?=[一二三四五六七八九十]+、|（[一二三四五六七八九十]+）|\(?\d+[.)])", t):
                para = para.replace("\n", "")
                if buf and len(buf) + len(para) > 450:
                    add(sid, "%03d" % k, "%s（第 %d 頁起）" % (M[sid]["title"], start), M[sid]["title"] + "\n" + buf); k += 1; buf = ""
                if not buf:
                    start = pno
                buf += ("\n" if buf else "") + para
        if buf:
            add(sid, "%03d" % k, "%s（第 %d 頁起）" % (M[sid]["title"], start), M[sid]["title"] + "\n" + buf)
for sid in ("pdf_disposable", "pdf_petstory"):
    skip(sid, "all", "文字多在圖片中，需 OCR 或人工整理")


# ---- 開放資料 ----
def rows(sid):
    b = (ROOT / M[sid]["file"]).read_bytes()
    try:
        s = b.decode("utf-8-sig")
    except UnicodeDecodeError:
        s = b.decode("cp950")
    return [{k.strip('﻿" '): (v or "").strip() for k, v in r.items() if k} for r in csv.DictReader(io.StringIO(s))]


def table(sid, title_of):
    skipcol = ("序號", "機關名稱", "機關代碼", "縣市別代碼")
    for i, r in enumerate(rows(sid)):
        add(sid, i, "%s－%s" % (M[sid]["title"], title_of(r)),
            M[sid]["county"] + "\n" + "\n".join("%s：%s" % (k, v) for k, v in r.items() if v and k not in skipcol))


table("od_121240", lambda r: r["大類別"] + " " + r["子類別"])
table("od_42247", lambda r: r["粗分類"] + " " + r["分類方式"])
table("od_42197", lambda r: r["可否回收"] + " " + r["回收物種類"])
# 新竹市來源檔的「不可回收物品範例」與「注意事項」兩欄內容對調（2026-12-01 逐列確認 30 列）；
# 先驗證特徵仍在，若來源日後修正會在此報錯，避免反向修錯。
hc = rows("od_86857")
chk = next(r for r in hc if r["項目"] == "一般用紙")
assert "先行除去" in chk["不可回收物品範例"] and "紙尿褲" in chk["注意事項"], "新竹市欄位可能已更正，請重新確認"
for i, r in enumerate(hc):
    ok = r["可回收物品範例"]
    no, how = r["注意事項"], r["不可回收物品範例"]
    none = ok.startswith("不可回收")
    add("od_86857", i, "新竹市垃圾分類－%s %s" % (r["分類"], r["項目"]),
        "新竹市\n類別：%s\n分類：%s %s" % (r["類別"], r["分類"], r["項目"]) + ("" if none or not ok else "\n可回收物品：" + ok)
        + ("\n%s：%s" % ("品項" if none else "不可回收物品", no) if no else "") + ("\n處理方式：" + how.replace("E-", "") if how else ""),
        reasons=["來源欄位對調，已依內容更正"])
for sid, kcol, vcol, unit in (("od_8997", "item", "collection_rate", "回收率"), ("od_34942", "county", "municipal_waste_recycling_rate", "一般廢棄物回收率")):
    by = {}
    for r in rows(sid):
        by.setdefault(r[kcol], []).append((int(r["year"]), r[vcol]))
    for k, v in sorted(by.items()):
        v.sort()
        add(sid, k, "%s－%s" % (M[sid]["title"], k), "%s（%s）最新%s：%d 年為 %s。歷年%s：\n" % (M[sid]["title"], k, unit, v[-1][0] if v[-1][0] > 1911 else v[-1][0] + 1911, v[-1][1], unit) + "、".join(
            "%d 年 %s" % (y if y > 1911 else y + 1911, x) for y, x in v))
for i, r in enumerate(rows("od_28200")):
    add("od_28200", r["issue_no"] + "-%d" % i, "資源回收電子報 %s：%s" % (r["issue_no"], r["title"]), r["title"] + "\n" + r["summary"],
        published=r["issue_no"][:4] + "-" + r["issue_no"][4:6], status="歷史資料", index=False)
skip("od_35090", "all", "數值序列，需要時直接查 CSV"); skip("od_89047", "all", "欄名為代碼，需對照欄位說明後再用")

# ---- 瀏覽器擷取的動態頁（data/raw/web/*.txt，第一行網址、第二行標題、第三行頁面更新日期） ----
for f in sorted((DATA / "raw/web").glob("*.txt")):
    url, title, pub, body = f.read_text(encoding="utf-8").split("\n", 3)
    sid = "web_" + f.stem
    M[sid] = dict(title=title, url=url, agency="環境部資源循環署", county="全國", kind="web", license=M["recycle_qa"]["license"])
    for i, part in enumerate(p for p in body.strip().split("\n\n") if p.strip()):
        add(sid, i, title, title + "\n" + part.strip(), published=pub)

# ---- 縣市官方頁面 ----
import sys
import counties
AG = {"連江縣": "連江縣環境資源局"}
crec, cskip = counties.build()
skipped += cskip
for r in crec:
    c = r["county"]; sid = "county_" + c
    M[sid] = dict(title=c + "官方分類資料", url=r["url"], agency=AG.get(c, c + "環境保護局") if c != "雲林縣" else "斗六市公所清潔隊", county=c, kind="county", license="待確認（各縣市網站條款）")
    add(sid, r["key"], r["title"], r["text"], url=r["url"], published=r["published"], reasons=r["reasons"], index=r.get("index", True))

ids = Counter(d["id"] for d in out)
assert max(ids.values()) == 1, [k for k, v in ids.items() if v > 1][:5]
P = DATA / "processed"; P.mkdir(exist_ok=True)
(P / "corpus.jsonl").write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in out), encoding="utf-8", newline="\n")
(P / "skipped.json").write_text(json.dumps(skipped, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
print("語料 %d 筆，可檢索 %d，待核對 %d，略過 %d" % (len(out), sum(d["index"] for d in out), sum(d["needs_review"] for d in out), len(skipped)))
print(Counter(d["source_id"] for d in out))
