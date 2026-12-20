"""
放置補償：從 out/drop_log.jsonl（每次放下後相機量到的誤差）算出每一格要預先補多少
=====================================================================================
2026-12-20 實機：放下的積木每格固定偏一個方向（右邊格子 x +6～8 mm、左邊紙類格 -5 mm，角度多約 +10°），
同一格每次差不多 → 放之前先反方向補，一次放準、不用重夾。

每筆記錄：格子中心 drop、這次用的補償 corr、量到的誤差 err（積木 - 格子中心）。
那個位置真正的偏差 = err + corr（補償過還剩的誤差，加回已經補的量）。
每格取中位數（至少 1 筆）；角度取全部的中位數。

  .venv\\Scripts\\python.exe scripts\\calibration\\handeye\\drop_correction.py            # 只印
  .venv\\Scripts\\python.exe scripts\\calibration\\handeye\\drop_correction.py --write    # 寫進 config/handeye.json 的 drop_correction
  --since "2026-12-20 20:00"   只用這個時間之後的記錄（相機或標定動過之後要重新累積）
"""
import argparse
import json
import math
import re

import numpy as np

from eco_robot.paths import CONFIG, OUT

CFG_JSON = CONFIG / "handeye.json"


def load(path, since=None):
    recs = []
    if not path.exists():
        return recs
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if since and r.get("time", "") < since:
            continue
        recs.append(r)
    return recs


def solve(recs, cells_cfg):
    """→ (cells [[x, y, dx, dy, n]], yaw, 說明)。格子用設定檔 drop_cells 的座標（離記錄 5 mm 內）。"""
    cells = [tuple(p) for v in cells_cfg.values() for p in v]
    groups = {}
    yaws = []
    for r in recs:
        d = r["drop"][:2]
        k = min(cells, key=lambda c: math.dist(c, d)) if cells else tuple(d)
        if math.dist(k, d) > 5.0:
            k = tuple(round(v, 1) for v in d)
        cx, cy, cyaw = (list(r.get("corr") or []) + [0.0, 0.0, 0.0])[:3]   # 舊記錄沒有 corr＝沒補償
        groups.setdefault(k, []).append((r["err_xy"][0] + cx, r["err_xy"][1] + cy))
        if r.get("err_yaw") is not None:
            yaws.append(r["err_yaw"] + cyaw)
    out = []
    for k, v in sorted(groups.items()):
        a = np.array(v)
        out.append([round(k[0], 1), round(k[1], 1), round(float(np.median(a[:, 0])), 2),
                    round(float(np.median(a[:, 1])), 2), len(v)])
    yaw = round(float(np.median(yaws)), 2) if yaws else 0.0
    return out, yaw


def main(a):
    cfg = json.loads(CFG_JSON.read_text(encoding="utf-8"))
    recs = load(OUT / "drop_log.jsonl", a.since)
    if not recs:
        raise SystemExit("out/drop_log.jsonl 沒有記錄：先跑一次分揀（放下後拍照確認會記）")
    cells, yaw = solve(recs, cfg.get("drop_cells", {}))
    print(f"{len(recs)} 筆記錄")
    for x, y, dx, dy, n in cells:
        print(f"  格子 ({x:6.1f}, {y:6.1f})：偏 x {dx:+.1f}、y {dy:+.1f} mm（{n} 筆）")
    print(f"  角度：放下後多轉 {yaw:+.1f}°")
    if a.write:
        v = json.dumps({"cells": cells, "yaw": yaw}, ensure_ascii=False)
        text = CFG_JSON.read_text(encoding="utf-8")
        m = re.search(r'"drop_correction": ', text)
        if m:                                              # 只換這一個值，其他設定的排版不動
            _, j = json.JSONDecoder().raw_decode(text, m.end())
            text = text[:m.end()] + v + text[j:]
        else:
            k = text.rindex("}")
            text = text[:k].rstrip() + ',\n "drop_correction": ' + v + "\n}\n"
        json.loads(text)
        CFG_JSON.write_text(text, encoding="utf-8")
        print("寫進", CFG_JSON)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--since", help="只用這個時間之後的記錄，例如 \"2026-12-20 20:00\"")
    main(ap.parse_args())
