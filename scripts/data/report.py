"""由 manifest 與 corpus 產生 data/資料清冊.md（不要手改，重跑即更新）。"""
from eco_robot.paths import DATA, ROOT as R
import json
from collections import Counter, defaultdict
from pathlib import Path
M = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
D = [json.loads(l) for l in (DATA / "processed/corpus.jsonl").read_text(encoding="utf-8").splitlines()]
S = json.loads((DATA / "processed/skipped.json").read_text(encoding="utf-8"))
F = json.loads((DATA / "failures.json").read_text(encoding="utf-8"))
by = defaultdict(list)
for d in D:
    by[d["source_id"]].append(d)
C = "基隆市 臺北市 新北市 桃園市 新竹市 新竹縣 苗栗縣 臺中市 彰化縣 南投縣 雲林縣 嘉義市 嘉義縣 臺南市 高雄市 屏東縣 宜蘭縣 花蓮縣 臺東縣 澎湖縣 金門縣 連江縣".split()
assert len(C) == 22
o = ["# 資料清冊", "", "由 `scripts/data/report.py` 產生。", "",
     "- 語料 %d 筆，其中預設可檢索 %d 筆、標記待核對 %d 筆" % (len(D), sum(d["index"] for d in D), sum(d["needs_review"] for d in D)),
     "- 下載失敗 %d 筆" % len(F), "", "## 來源", "", "| 來源 | 機關 | 筆數 | 可檢索 | 待核對 | 下載日 | 授權 |", "|---|---|---:|---:|---:|---|---|"]
for sid in sorted(set(M) | set(by)):
    m, ds = M.get(sid), by[sid]
    t, u, a, l = (m["title"], m["url"], m["agency"], m["license"]) if m else (ds[0]["title"], ds[0]["source_url"], ds[0]["agency"], ds[0]["license"])
    o.append("| [%s](%s) | %s | %d | %d | %d | %s | %s |" % (t, u.replace(" ", "%20"), a, len(ds), sum(d["index"] for d in ds), sum(d["needs_review"] for d in ds), m["checked"] if m else "瀏覽器擷取", l))
o += ["", "## 待核對原因", ""] + ["- %s：%d 筆" % kv for kv in Counter(d["review_reason"] for d in D if d["needs_review"]).most_common()]
o += ["", "## 略過", ""] + ["- `%s`：%s" % (s["id"], s["why"]) for s in S]
CM = json.loads((DATA / "county_manifest.json").read_text(encoding="utf-8"))
o += ["", "縣市下載失敗：%d" % len(CM["failures"])]
KIND = [("塑膠", "塑膠|寶特瓶|PET"), ("紙", "紙"), ("玻璃", "玻璃"), ("電池", "電池"), ("廚餘", "廚餘")]
import re
NOTE = {"雲林縣": "僅斗六市清潔隊，不代表全縣", "臺東縣": "無完整分類表，只有單項問答", "花蓮縣": "多為 2019–2021 年內容", "臺南市": "分類表概略，另有單項問答", "苗栗縣": "自治法規 91 年修正＋廚餘 2.0 說明",
        "嘉義縣": "多為未標日期宣導文件", "澎湖縣": "附件需人工下載", "桃園市": "官網無法連線", "連江縣": "找不到官方分類頁", "屏東縣": "只有項目清單", "嘉義市": "海報轉錄", "金門縣": "海報轉錄"}
cs = defaultdict(list)
for d in D:
    if d["county"] in C and d["index"]:
        cs[d["county"]].append(d)
o += ["", "## 縣市分類規定涵蓋（有資料 %d / 22；五類都有 %d / 22）" % (len(cs), sum(all(re.search(p, " ".join(x["text"] for x in v)) for _, p in KIND) for v in cs.values())), "",
      "「有」代表文字提到該類，不代表規定完整或現行。", "", "| 縣市 | 筆數 | 待核對 | " + " | ".join(k for k, _ in KIND) + " | 備註 |", "|---|---:|---:|" + "---|" * (len(KIND) + 1)]
for c in C:
    t = " ".join(d["text"] for d in cs[c]) if c in cs else ""
    o.append("| %s | %d | %d | %s | %s |" % (c, len(cs[c]), sum(d["needs_review"] for d in cs[c]), " | ".join("有" if re.search(p, t) else "缺" for _, p in KIND), NOTE.get(c, "")))
(R / "docs/資料清冊.md").write_text("\n".join(o) + "\n", encoding="utf-8", newline="\n")
print(sum(bool(cs[c]) for c in C), "縣市")
