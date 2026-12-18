"""下載全國層官方資料（及已開放的縣市分類資料）到 data/raw，並寫入 data/manifest.json。

用法：python scripts/data/collect.py
- 每次請求間隔 1 秒；遵守各站 robots.txt 的允許範圍。
- 內容沒變就不改檔案與 first_seen；內容有變會更新 sha256 與 changed_at。
- 政府開放資料的下載網址由目錄即時取得，不把網址中的 api_key 寫進任何檔案。
"""
from eco_robot.paths import DATA, ROOT
import csv, hashlib, html, io, json, re, sys, time, urllib.parse, urllib.request
from datetime import date
from pathlib import Path

RAW, MANIFEST = DATA / "raw", DATA / "manifest.json"
TODAY = date.today().isoformat()
UA = {"User-Agent": "Mozilla/5.0 (research corpus collector)"}
OGDL = "政府資料開放授權條款-第1版"
MOENV = "CC BY 4.0（環境部網站資料開放宣告：須註明出處、不得再授權）"
MOENV_CHECK = MOENV + "；本子站是否適用待確認"
LAW = "法律、命令不受著作權保護（著作權法第9條）"

old = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
manifest, failures = dict(old), []


def get(url, tries=3):
    url = urllib.parse.quote(html.unescape(url), safe=":/?&=%#+,;@~()*!$'")
    for i in range(tries):
        time.sleep(1 + 2 * i)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except Exception as e:
            err = e
    raise err


def save(sid, name, data, **meta):
    p = RAW / name
    p.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(data).hexdigest()
    prev = old.get(sid, {})
    rec = dict(meta, file=str(p.relative_to(ROOT)), bytes=len(data), sha256=digest,
               first_seen=prev.get("first_seen", TODAY), checked=TODAY,
               changed_at=prev.get("changed_at", TODAY) if prev.get("sha256") == digest else TODAY)
    p.write_bytes(data)
    manifest[sid] = rec
    print("ok  ", sid, len(data))


def fetch(sid, name, url, check=None, **meta):
    try:
        d = get(url)
        if check and not d.startswith(check):
            raise ValueError("檔案格式不符：%r" % d[:20])
        save(sid, name, d, url=meta.pop("show_url", url), **meta)
    except Exception as e:
        msg = re.sub(r"api_key=[^&\s]+", "api_key=***", "%s: %s" % (type(e).__name__, e))
        failures.append({"id": sid, "error": msg, "date": TODAY})
        print("FAIL", sid, msg)


# 1. 法規
for pcode, title in [("O0120001", "環境教育法"), ("O0050001", "廢棄物清理法"), ("O0050049", "資源循環推動法")]:
    fetch("law_" + pcode, "law/%s.html" % pcode, "https://law.moj.gov.tw/LawClass/LawAll.aspx?pcode=" + pcode,
          title=title, agency="全國法規資料庫", license=LAW, county="全國", kind="law")

# 2. 資源回收網常見問答（逐分類抓，保留分類；再與「全部」比對是否漏抓）
B = "https://recycle.moenv.gov.tw/api/QA/"
try:
    cats = json.loads(get(B + "GetQACategoryList"))
    allq = {}
    n = json.loads(get(B + "GetQAData/0/0/1/"))["Totalpages"]
    for pg in range(1, n + 1):
        for q in json.loads(get(B + "GetQAData/0/0/%d/" % pg))["QAData"]:
            allq[q["QAId"]] = dict(q, categories=[])
    for c in cats:
        if not c["value"]:
            continue
        for path in ("%d/0" % c["value"], "0/%d" % c["value"]):
            pg, total = 1, 1
            while pg <= total:
                j = json.loads(get(B + "GetQAData/%s/%d/" % (path, pg)))
                total = min(j["Totalpages"] or 0, 60)
                if path.startswith("0/") and total == n:
                    break  # 伺服器忽略子分類
                for q in j["QAData"]:
                    allq.setdefault(q["QAId"], dict(q, categories=[]))
                    if c["label"] not in allq[q["QAId"]]["categories"]:
                        allq[q["QAId"]]["categories"].append(c["label"])
                pg += 1
    qs = sorted(allq.values(), key=lambda q: q["QAId"])
    save("recycle_qa", "recycle/qa.json", json.dumps(qs, ensure_ascii=False, indent=1).encode(),
         url="https://recycle.moenv.gov.tw/Services/QA", title="資源回收網常見問答", agency="環境部資源循環署",
         license=MOENV_CHECK, county="全國", kind="qa", items=len(qs))
except Exception as e:
    failures.append({"id": "recycle_qa", "error": repr(e), "date": TODAY}); print("FAIL recycle_qa", repr(e))

# 3. 環境部 PDF
R = "https://recycle.moenv.gov.tw"
for sid, title, url in [
    ("pdf_discharge", "一般廢棄物回收項目排出方式", R + "/QA/pdf/一般廢棄物回收項目排出方式.pdf"),
    ("pdf_items36", "公告應回收廢棄物項目（9大類36項）", R + "/Download/5/公告應回收廢棄物項目_9大類36項.pdf"),
    ("pdf_disposable", "行政機關、學校減少使用免洗餐具及包裝飲用水作業指引", R + "/Content/pdf/行政機關、學校減少使用免洗餐具及包裝飲用水作業指引.pdf"),
    ("pdf_petstory", "寶特瓶歷險記", "https://www.reca.gov.tw/smmdbapi/CirculationDownload/1/a9b613c5-52bb-4dd9-9cfe-7a7f23683381/07_寶特瓶歷險記.pdf"),
]:
    fetch(sid, "pdf/%s.pdf" % sid, url, check=b"%PDF", title=title, agency="環境部資源循環署", license=MOENV_CHECK, county="全國", kind="pdf")

# 4. 環境教育政策文件與 FAQ（robots.txt 允許 /EEISDNC/）
E = "https://eeis.moenv.gov.tw"
try:
    page = get(E + "/EEISDNC/Home/Resources").decode("utf-8", "ignore")
    links = [(html.unescape(h), re.sub(r"\s+", " ", html.unescape(re.sub("<[^>]+>", "", t))).strip())
             for h, t in re.findall(r'(?s)<a[^>]+href="([^"]*Attachment/Output[^"]*)"[^>]*>(.*?)</a>', page)]
    for sid, pat, title in [("pdf_guideline", r"環境教育綱領", "國家環境教育綱領"),
                            ("pdf_actionplan", r"行動方案\(113年-116年\)", "國家環境教育行動方案（113–116年）"),
                            ("pdf_report114", r"114年國家環境教育行動方案執行成果", "114年國家環境教育行動方案執行成果報告")]:
        m = [h for h, t in links if re.search(pat, t)]
        if m:
            fetch(sid, "pdf/%s.pdf" % sid, E + m[0], check=b"%PDF", title=title, agency="環境部", license=MOENV, county="全國", kind="pdf")
        else:
            failures.append({"id": sid, "error": "頁面找不到連結", "date": TODAY}); print("FAIL", sid, "no link")
except Exception as e:
    failures.append({"id": "eeis_resources", "error": repr(e), "date": TODAY}); print("FAIL eeis", repr(e))
fetch("eeis_faq", "eeis/faq.html", E + "/EEISDNC/Home/FaqZone", title="環境探索館常見問題", agency="環境部", license=MOENV, county="全國", kind="faq")

# 5. 政府資料開放平臺
try:
    csv.field_size_limit(10 ** 9)
    cat = {r["資料集識別碼"]: r for r in csv.DictReader(io.StringIO(get("https://data.gov.tw/datasets/export/csv").decode("utf-8-sig")))}
    for did, county in [("8997", "全國"), ("34942", "全國"), ("35090", "全國"), ("89047", "全國"), ("28200", "全國"),
                        ("121240", "臺北市"), ("42247", "宜蘭縣"), ("42197", "宜蘭縣"), ("86857", "新竹市")]:
        r = cat.get(did)
        if not r:
            failures.append({"id": "od_" + did, "error": "目錄查無此資料集", "date": TODAY}); continue
        fmt, urls = r["檔案格式"].split(";"), r["資料下載網址"].split(";")
        i = next((k for k, f in enumerate(fmt) if f.strip().upper() == "CSV"), 0)
        url = urls[i]
        if "data.moenv.gov.tw" in url:
            url = re.sub(r"sort=[^&]*&?", "", url)
        fetch("od_" + did, "opendata/%s.csv" % did, url, show_url="https://data.gov.tw/dataset/" + did,
              title=r["資料集名稱"], agency=r["提供機關"], license=r["授權方式"], county=county,
              published=r["詮釋資料更新時間"][:10], kind="table")
except Exception as e:
    failures.append({"id": "opendata", "error": repr(e), "date": TODAY}); print("FAIL opendata", repr(e))

MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
(DATA / "failures.json").write_text(json.dumps(failures, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
print("來源 %d，失敗 %d" % (len(manifest), len(failures)))
