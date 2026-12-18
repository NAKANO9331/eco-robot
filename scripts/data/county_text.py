"""縣市原始檔 → 純文字（供 build_corpus 使用）。"""
from eco_robot.paths import DATA, ROOT
import html, json, re
from pathlib import Path
from urllib.parse import urlsplit
NAV = json.loads((DATA / "raw/county/_nav.json").read_text(encoding="utf-8"))


def decode(b):
    for e in ("utf-8", "cp950"):
        try:
            return b.decode(e)
        except UnicodeDecodeError:
            pass
    return b.decode("cp950" if re.search(rb"(?i)charset=.?big5", b[:3000]) else "utf-8", "ignore")


def lines(s):
    s = re.sub(r"(?s)<!--.*?-->|<(script|style|noscript|head|svg)\b.*?</\1>", " ", s)
    s = re.sub(r"(?i)</t[dh]>\s*<t[dh]", "｜<td", s)
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"(?i)<(br|/p|/li|/tr|/div|/h\d|/dt|/dd|/a|/span(?= ?<span))\b[^>]*>", "\n", s)
    s = html.unescape(re.sub(r"<[^>]*>", "", s))
    return [l for l in (re.sub(r"[ \t\xa0\u3000]+", " ", x).strip() for x in s.split("\n")) if l and l not in ("｜", ":::")]


def page_lines(path, url):
    k = "%s://%s/" % urlsplit(url)[:2]
    nav = set(lines(NAV.get(k, "")))
    return [l for l in lines(decode((ROOT / path).read_bytes())) if l not in nav]


def rows(path):
    s = decode((ROOT / path).read_bytes())
    return [[re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", c))).strip() for c in re.findall(r"(?s)<td\b[^>]*>(.*?)</td>", r)]
            for r in re.findall(r"(?s)<tr\b[^>]*>(.*?)</tr>", s)]
