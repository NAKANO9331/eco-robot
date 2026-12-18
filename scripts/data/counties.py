"""縣市原始檔 → 語料段落。每頁指定起訖標記；標記不見就報錯，不猜。"""
from eco_robot.paths import DATA, ROOT
import json, logging, re
from pathlib import Path
import pdfplumber
from county_text import page_lines, rows
logging.getLogger("pdfminer").setLevel(logging.ERROR)
END = r"^(聯絡單位|聯絡人|臺中市通過廚餘檢核|歡迎加入【|謝謝你們|總計瀏覽|網站維護|回上一頁|回最上面|回前頁|回頂端|回首頁|相關圖片|相關檔案|瀏覽人次|總瀏覽人數|承辦人|其他選頂|資料來源：|.{2,4}縣政府：|上版日期|更新日期|發布單位|文章最後更新|回收申報系統$)"
# 網址片段: (起始行 regex, 是否含起始行, 法規?, 待核對原因)
SPEC = {
 "GL000659": (r"^第 一 條", 1, "law", ""),
 "02e5eb9190": (r"Q1：", 1, "", ""),
 "convenience/recycling": (r"資源回收日｜清潔隊電話|^新竹縣鄉鎮市公所", 1, "", ""),
 "FL033541": (r"^第 1 條", 1, "law", "91 年修正的自治法規，需確認是否現行"),
 "s=871558": (r"^為使廚餘分類", 1, "", ""),
 "recying_11": (r"^民眾於家戶垃圾排出前", 1, "", ""),
 "recying_02": (r"^資源回收管道及項目", 0, "", ""),
 "recying_15": (r"^請惜食減量", 1, "", ""),
 "C15730": (r"垃圾分類三步驟", 1, "", ""),
 "C322": (r"回收標誌", 1, "", ""),
 "s=323704": (r"^很多鄉親", 1, "", "僅斗六市清潔隊說明，不代表全縣"),
 "cp.aspx?n=3992": (r"^一、 ?垃圾分三類", 1, "", "寫應回收項目 14 類，與現行 9 類 36 項不同"),
 "s=3736370": (r"細分類的工作|本市公告資源回收項目", 1, "", "項目說明概略"),
 "20210406085158305": (r"^認識回收標誌", 1, "", ""),
 "mode05_view": (r"^20\d\d-\d\d-\d\d$", 0, "", ""),
 "StaticPage/table": (r"^資源回收分類表", 0, "sections", ""),
 "management07": (r"^生廚餘類（未烹煮）｜1｜", 1, "rows", ""),
 "article_id=317": (r"^1\. ?何謂垃圾強制分類", 1, "", "2019 年頁面"),
 "article_id=316": (r"^1\. ?舊衣", 1, "", "2021 年頁面"),
 "article_id=4828": (r"^花蓮縣政府為保障", 1, "", ""),
 "s=110599": (r"^為推廣紙類容器", 1, "", ""),
 "n=15185&s=": (r"列印內容", 0, "", ""),
}
SKIP = {"article_id=312": "內容截斷且洗衣機規格與現行不同", "a4SPage": "與逐項查詢表重複且混入選單", "cl.aspx?n=7903": "附件清單頁", "cp.aspx?n=8102": "附件清單頁", "s=1224661": "附件清單頁",
        "mode05.aspx": "問答清單頁", "management06": "與回收分類表重複", "News9.aspx": "清單頁", "News_Content.aspx?n=6B27569C": "附件清單頁",
        "sms=13355": "問答清單頁", "home.jsp": "附件清單頁", "kepb.kinmen.gov.tw": "只有業務簡介或附件清單"}
PDF_SKIP = {"認識塑膠材質回收辨識碼": "與「回收觀念」內容相同", "pdf(68.49 KB)": "機車廢輪胎回收聯絡表", "電池回收三部曲": "文字多在圖片中", "資源回收海報": "與回收項目海報重複，未轉錄", "居家分類圖": "圖片，未轉錄", "5.25MB": "宣導海報，未轉錄", "6.32MB": "宣導海報，未轉錄"}


def chunks(ls, size=420):
    out, buf = [], ""
    for l in ls:
        if buf and len(buf) + len(l) > size:
            out.append(buf); buf = ""
        buf += ("\n" if buf else "") + l
    return out + ([buf] if buf else [])


def build():
    """yield dict(county,key,title,text,url,published,reasons)；skipped 由第二個回傳值"""
    man = json.loads((DATA / "county_manifest.json").read_text(encoding="utf-8"))["files"]
    out, skip, items, used = [], [], {}, set()
    trans = json.loads((DATA / "county_transcripts.json").read_text(encoding="utf-8"))
    for m in man:
        c, u, f = m["county"], m["url"], m["file"]
        fid = Path(f).stem.split("_")[-1]
        add = lambda k, t, x, pub="", rs=(): out.append(dict(county=c, key="%s:%s" % (fid, k), title=t, text=x, url=u, published=pub, reasons=[r for r in rs if r]))
        if "z6Recycle" in u:
            for r in rows(f):
                if len(r) >= 5 and r[0].isdigit() and r[0] not in items:
                    items[r[0]] = 1
                    add(r[0], "彰化縣分類指引－" + r[2], "彰化縣\n物品：%s\n環保局建議分類：%s\n排出規定：%s" % (r[2], r[3], r[4]))
            continue
        ts = [t for t in trans if t["county"] == c and t["match"] in m["title"] and m["type"] == "pdf"]
        if ts:
            for i, t in enumerate(ts):
                used.add(t["title"])
                add(i, t["title"], t["text"], t["published"], ["圖片海報人工轉錄，需核對", "海報罰鍰寫 1200~1600 元，與廢清法不符，未收錄該句" if c == "金門縣" else ""])
            continue
        if m["type"] != "html":
            why = next((w for k, w in PDF_SKIP.items() if k in m["title"]), "") or ("非 PDF 附件，未解析" if m["type"] != "pdf" else "")
            txt = ""
            if not why:
                with pdfplumber.open(ROOT / f) as p:
                    txt = "\n".join(pg.extract_text() or "" for pg in p.pages)
                if len(txt) < 100:
                    why = "文字多在圖片中"
            if why:
                skip.append({"id": "county:%s:%s" % (c, m["title"]), "why": why}); continue
            paras = [x for x in re.split(r"(?<=[。？！])\n?", txt.replace("\n", "")) if x.strip()]
            for i, x in enumerate(chunks(paras)):
                add(i, "%s－%s" % (c, m["title"]), "%s %s\n%s" % (c, m["title"], x), "", ["未標日期的宣導文件", "提到舊機關名稱，可能過時" if "環保署" in x else ""])
            continue
        why = next((w for k, w in SKIP.items() if k in u), "")
        if "news_content.aspx?n=15185" in u.lower():
            why = ""
        if why:
            skip.append({"id": "county:%s:%s" % (c, u), "why": why}); continue
        if "category15" in u:
            ls = page_lines(f, u); d = re.search(r"更新日期：(\d{4})/(\d\d)/(\d\d)", " ".join(ls))
            for i, r in enumerate(rows(f)):
                r = [x for x in r if x]
                if len(r) >= 2 and r[0] != "分類":
                    # 易混淆物品逐條獨立成筆，避免不同物品的規定混在一起
                    for j, x in enumerate(y.strip() for y in (r[2].split("*") if len(r) > 2 else []) if y.strip()):
                        add("%d-%d" % (i, j), "新北市易混淆物品（%s）" % r[0], "新北市\n分類：%s（易混淆物品）\n%s" % (r[0], x), "-".join(d.groups()))
                    add(i, "新北市回收項目－" + r[0], "新北市\n分類：%s\n範例物品：%s%s" % (r[0], r[1], ""), "-".join(d.groups()))
            continue
        sp = next((v for k, v in SPEC.items() if k in u), None)
        assert sp, "沒有解析規格：" + u
        ls = page_lines(f, u)
        st = next((i for i, l in enumerate(ls) if re.search(sp[0], l)), None)
        assert st is not None, "找不到起始標記：%s %s" % (c, u)
        body = ls[st + (0 if sp[1] else 1):]
        en = next((i for i, l in enumerate(body) if i and re.search(END, l)), len(body))
        body = [re.sub(r"(新聞)?聯絡人[:：].*", "", l).strip() for l in body[:en]]
        body = [re.sub(r"回上一頁$", "", l).strip() for l in body]
        body = [l for l in body if l]
        alltxt = " ".join(ls)
        for lab in ("修正日期", "更新日期", "文章最後更新日期", "公發布日", "上版日期", "日期"):
            d = re.search(lab + r"[:：]?｜?\s*(?:民國 ?)?(\d{2,4}) ?[-/年] ?(\d{1,2}) ?[-/月] ?(\d{1,2})", alltxt)
            if d:
                break
        if "mode05_view" in u:
            d = re.search(r"(20\d\d)-(\d\d)-(\d\d)", alltxt)
        pub = "%d-%02d-%02d" % ((lambda y: y if y > 1911 else y + 1911)(int(d[1])), int(d[2]), int(d[3])) if d else ""
        name = m["title"] or ("一般廢棄物分類回收項目及清除辦法" if c == "基隆市" else "一般廢棄物分類回收及清除辦法" if sp[2] else "") or "資源回收分類說明"
        rs = [sp[3], "發布日早於 2018" if pub and pub < "2018" else ""]
        if sp[2] == "law":
            txt = re.sub(r"\n(?!(第 \S+ 條|[一二三四五六七八九十]+、|（))", "", "\n".join(body))
            for i, a in enumerate(x for x in re.split(r"\n(?=第 ?\S+ ?條)", txt) if x.strip()):
                h = re.match(r"第 ?\S+ ?條", a)
                add(i, "%s%s %s" % (c, name, h[0] if h else ""), "%s%s\n%s" % (c, name, a), pub, rs)
        elif sp[2] == "sections":  # 標題行後面接「可回收物品」
            gs = []
            for i, l in enumerate(body):
                if i + 1 < len(body) and body[i + 1].startswith("可回收物品") and "：" not in l:
                    gs.append([l])
                elif gs:
                    gs[-1].append(l)
            for i, g in enumerate(gs):
                add(i, "%s－%s" % (c, g[0]), "%s\n%s" % (c, "\n".join(g)), pub, rs)
        elif sp[2] == "rows":
            js = []
            for l in body:
                if re.match(r".{1,4}廚餘類（", l):
                    js.append(l)
                elif js and not re.search(r"備註|注意|^※", js[-1][-2:] + l[:3]):
                    js[-1] += l
            for i, l in enumerate(js):
                add(i, "%s廚餘分類" % c, "%s\n%s" % (c, l.strip("｜")), pub, rs)
        else:
            if "article_id=31" in u:
                gs = re.split(r"\n(?=\d+\. ?\S)", "\n".join(body)); parts = [y for g in gs for y in chunks(g.split("\n"), 700)]
            else:
                parts = chunks([m["title"]] + body if m["title"] else body)
            place = "雲林縣斗六市" if m["note"] else c
            for i, x in enumerate(parts):
                add(i, "%s－%s" % (place, name), "%s\n%s" % (place, x), pub, rs)
    for r in out:
        if r["county"] == "新竹縣" and "廢玻璃類｜可回收｜1. 鋁容器類" in r["text"]:
            r["index"] = False
            r["reasons"].append("來源把鋁容器的內容誤植在廢玻璃類")
    miss = [t["title"] for t in trans if t["title"] not in used]
    assert not miss, "轉錄找不到對應原檔：%s" % miss
    return out, skip
