"""縣市官方分類資料 → data/raw/county/ 與 data/county_manifest.json。
遵守 robots.txt、正常驗證 TLS；被阻擋或連不上就記入失敗，不繞過。
"""
from eco_robot.paths import DATA, ROOT
import hashlib, html, json, re, time, urllib.parse as up, urllib.request as ur, urllib.robotparser as rb
from datetime import date
from pathlib import Path
OUT = DATA / "raw/county"; OUT.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (research corpus collector)"}
robots, man, fail = {}, [], []
# (縣市, 網址, 要追蹤的連結文字 regex 或 None, 範圍註記)
P = [
 ("基隆市", "https://exlaw.klcg.gov.tw/LawContent.aspx?media=print&id=GL000659", None, ""),
 ("新北市", "https://recycle.ntpc.gov.tw/Article/Index/category15", None, ""),
 ("新北市", "https://recycle.ntpc.gov.tw/Article/Content/02e5eb9190b24e25bc97b9c835c74fac", None, ""),
 ("新竹縣", "https://www.hcepb.gov.tw/convenience/recycling", None, ""),
 ("苗栗縣", "https://law.miaoli.gov.tw/glrsnewsout/LawContent.aspx?id=FL033541", None, ""),
 ("苗栗縣", "https://www.miaoli.gov.tw/News_Content2.aspx?n=285&sms=9462&s=871558", None, ""),
 ("臺中市", "https://recycle.epb.taichung.gov.tw/recying/recying_11.asp", None, ""),
 ("臺中市", "https://recycle.epb.taichung.gov.tw/recying/recying_02.asp", None, ""),
 ("臺中市", "https://recycle.epb.taichung.gov.tw/recying/recying_15.asp", None, ""),
 ("彰化縣", "https://www.chepb.gov.tw/u5097336134360935289/a4SPage", None, ""),
 ("南投縣", "https://www.ntepb.gov.tw/sub/news/Details.aspx?Parser=9%2C19%2C333%2C320%2C%2C%2C15730", None, ""),
 ("南投縣", "https://www.ntepb.gov.tw/sub/content/index.aspx?Parser=1%2C19%2C339%2C322", None, ""),
 ("雲林縣", "https://clean-dl.yunlin.gov.tw/News_Content.aspx?n=9463&s=323704", None, "僅斗六市"),
 ("嘉義市", "https://epb.chiayi.gov.tw/cl.aspx?n=7903", r"^pdf$", ""),
 ("嘉義縣", "https://cyepb.cyhg.gov.tw/cp.aspx?n=3992", None, ""),
 ("嘉義縣", "https://cyepb.cyhg.gov.tw/cp.aspx?n=8102", r"^pdf\(", ""),
 ("嘉義縣", "https://cyepb.cyhg.gov.tw/News_Content.aspx?n=3948&s=1224661", r"^pdf\(", ""),
 ("臺南市", "https://web.tainan.gov.tw/epb/News_Content.aspx?n=15951&s=3736370", None, ""),
 ("臺南市", "https://recycle.tnepb.gov.tw/mode02.aspx?boss=20210406085158305", None, ""),
 ("臺南市", "https://recycle.tnepb.gov.tw/mode05.aspx?boss=20210406085237628", r"？$", ""),
 ("高雄市", "https://recycle.ksepb.kcg.gov.tw/StaticPage/table", None, ""),
 ("高雄市", "https://ksepb.kcg.gov.tw/StaticPage/management06", None, ""),
 ("高雄市", "https://ksepb.kcg.gov.tw/StaticPage/management07", None, ""),
 ("屏東縣", "https://www.ptepb.gov.tw/News9.aspx?n=6B27569C255F6B27&CategorySN=2244", r"^一定要資源回收項目$|愛回收宣導海報", ""),
 ("屏東縣", "https://www.ptepb.gov.tw/News9.aspx?n=6B27569C255F6B27&CategorySN=2245", r"^一定要回收廚餘項目$", ""),
 ("花蓮縣", "https://www.hlepb.gov.tw/cht/index.php?code=list&flag=detail&ids=142&article_id=317", None, ""),
 ("花蓮縣", "https://www.hlepb.gov.tw/cht/index.php?code=list&flag=detail&ids=142&article_id=316", None, ""),
 ("花蓮縣", "https://www.hlepb.gov.tw/cht/index.php?code=list&flag=detail&ids=142&article_id=312", None, ""),
 ("花蓮縣", "https://www.hlepb.gov.tw/cht/index.php?code=list&flag=detail&ids=38&article_id=4828", None, ""),
 ("臺東縣", "https://ttepb.taitung.gov.tw/News_Content.aspx?n=13490&s=110599", None, ""),
 ("臺東縣", "https://ttepb.taitung.gov.tw/News.aspx?n=15185&sms=13355", r"怎麼丟棄|行李箱|安全帽|巨大垃圾|應注意事項", ""),
 ("澎湖縣", "https://www.phepb.gov.tw/home.jsp?id=18&act=view&dataserno=202506250001", r"對應處理方式", ""),
 ("金門縣", "https://kepb.kinmen.gov.tw/News_Content.aspx?n=4AC61995A9BD8242&sms=FFB85E20EEF53B97&s=0098D272B6540E82", r"(?i)pdf", ""),
 ("金門縣", "https://kepb.kinmen.gov.tw/cp.aspx?n=F8A9195DEB5AFBD6", None, ""),
]
P += [("彰化縣", "https://www.chepb.gov.tw/z6Recycle?pagen=%d" % i, None, "") for i in range(1, 31)]


def allowed(u):
    s = up.urlsplit(u); k = s.scheme + "://" + s.netloc
    if k not in robots:
        r = rb.RobotFileParser()
        try:
            b = ur.urlopen(ur.Request(k + "/robots.txt", headers=UA), timeout=20).read().decode("utf-8", "ignore")
            r.parse([] if "<html" in b.lower() else b.splitlines())
        except Exception:
            r.parse([])
        robots[k] = r
    return robots[k].can_fetch("*", u)


def get(u):
    if not allowed(u):
        raise PermissionError("robots.txt 禁止")
    time.sleep(1)
    with ur.urlopen(ur.Request(u, headers=UA), timeout=45) as r:
        return r.read(), r.geturl(), r.headers.get("Content-Type", "")


def dec(b):
    for e in ("utf-8", "cp950"):
        try:
            return b.decode(e)
        except UnicodeDecodeError:
            pass
    # Big5 網頁偶有造字：若宣告 big5 就以 cp950 忽略壞字
    return b.decode("cp950" if re.search(rb"(?i)charset=.?big5", b[:3000]) else "utf-8", "ignore")


norm = lambda u: up.quote(html.unescape(u), safe=":/?&=%#+,;@~()*!$'")
t1 = lambda s: re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s))).strip()
done, stop = set(), set()


def one(county, url, follow, note, title=""):
    if "名單清冊" in title:  # 業者名單含個人姓名電話，與用途無關
        return
    url = norm(url)
    if url in done or ("z6Recycle" in url and "ch" in stop):
        return
    done.add(url)
    try:
        b, final, ct = get(url)
        pdf = b[:4] == b"%PDF"
        ext = ".pdf" if pdf else ".html" if b"<" in b[:2000] and b[:2] != b"PK" and b[:3] != b"\xff\xd8\xff" else ".bin"
        if "z6Recycle" in url and len(re.findall(rb"<tr", b)) < 2:
            stop.add("ch"); return
        h = hashlib.sha256(b).hexdigest()
        f = OUT / ("%s_%s%s" % (county, hashlib.md5(url.encode()).hexdigest()[:8], ext))
        f.write_bytes(b)
        man.append(dict(county=county, url=url, title=title, note=note, file=str(f.relative_to(ROOT)), sha256=h, type=ext[1:], checked=date.today().isoformat()))
        print("ok  ", county, ext, len(b), title or url[:70], flush=True)
        if follow and ext == ".html":
            s = dec(b); last = ""
            for m in re.finditer(r'(?s)<a\b[^>]*?href=["\']([^"\']+)["\'][^>]*>(.*?)</a>', s):
                x = t1(m[2])
                if re.search(follow, x) and not m[1].startswith(("#", "javascript")):
                    tail = re.sub(r"\s+", " ", t1(s[max(0, m.start() - 900):m.start()])).split(" ")
                    name = x if not re.match(r"(?i)pdf", x) else next((w for w in reversed(tail) if len(w) > 3 and not re.match(r"(?i)(doc|odt|pdf|KB|MB|[\d.]+)", w) and "<" not in w and "=" not in w), x)
                    one(county, up.urljoin(final, html.unescape(m[1])), r"(?i)pdf|下載" if "ptepb" in final else None, note, name)
    except Exception as e:
        fail.append(dict(county=county, url=url, error="%s: %s" % (type(e).__name__, str(e)[:120]))); print("FAIL", county, url[:80], fail[-1]["error"], flush=True)


for x in P:
    one(*x)
(DATA / "county_manifest.json").write_text(json.dumps(dict(files=man, failures=fail), ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
# 同站首頁：解析時用來扣除選單
nav = {}
for m in man:
    if m["type"] == "html":
        s = up.urlsplit(m["url"]); k = s.scheme + "://" + s.netloc + "/"
        if k not in nav:
            try:
                nav[k] = dec(get(k)[0])
            except Exception:
                nav[k] = ""
(OUT / "_nav.json").write_text(json.dumps(nav, ensure_ascii=False), encoding="utf-8", newline="\n")
print(len(man), "檔", len(fail), "失敗", len({m["county"] for m in man}), "縣市")
