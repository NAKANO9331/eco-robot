"""
可回收物辨識模型庫：統一輸出、可多模型集成
==========================================
每個模型輸出 [Det(cls, conf, box, mask, source)]，cls 已換成臺灣分類
（paper / paper_container / plastic / metal / glass / general / food_waste）。
只會畫框（沒有輪廓）的模型 mask=None，3D 定位時改用「框內高於桌面的點」。

系統採用 own+edwin（compare_models.py 在驗證集 300 張上的可回收物平均 AP50：
own 0.375、edwin 0.141、own+edwin 0.389）：
  own    自己用 TACO / Open Images / ZeroWaste 訓練的 YOLOv8n-seg，臺灣 7 類，有輪廓
  edwin  YOLO11m-seg（github.com/Edwinkjohnson/Waste_Analysis_Computer_Vision），
         5 類，金屬、玻璃較強；授權未註明，僅供學習研究
評估過但落選（平均 < 0.05）：siyad（YOLO11n）、santanu（YOLOv8m）、YOLOE-26s 開放詞彙。

    python -m eco_robot.vision.model_zoo list
    python -m eco_robot.vision.model_zoo download all
    python -m eco_robot.vision.model_zoo predict own+edwin assets/demo_photos      # → out/predict_own_edwin/

要加入新模型：在 ZOO 加一筆（kind = seg 或 det），在 MAPS 寫類別對應，
再用 compare_models.py 評估，可信度會自動寫入 config/model_trust.json。
"""
import argparse
import os
import re
import sys
import urllib.request
from dataclasses import dataclass
from typing import Optional

import numpy as np

from eco_robot.paths import ROOT

ZOO_DIR = os.path.join(ROOT, "weights", "zoo")

RECYCLABLE = ["paper", "paper_container", "plastic", "metal", "glass"]

def _n(s):
    """類別名稱正規化：拆開駝峰（aluminumCan → aluminum can）、去掉資料集後綴（_awss）、
    最後只留英文字母，讓 'Aluminum can'、'aluminum_can'、'aluminumCan_awss' 都對得上。"""
    s = re.sub(r"_(awss|v\d+)$", "", str(s).strip())
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)
    return re.sub(r"[^a-z]", "", s.lower())


# 開源模型的類別名稱 → 臺灣分類（名稱會先轉小寫、底線換空白再比對）
MAPS = {
    "own": {c: c for c in ["paper", "paper_container", "plastic", "metal", "glass", "general",
                           "food_waste"]},
    "edwin": {"glass": "glass", "household waste": "general", "metal": "metal",
              "paper cardboard": "paper", "plastic": "plastic"},
}

GH = "https://github.com/{repo}/raw/HEAD/{path}"
ZOO = {
    "own":      dict(kind="seg", file=os.path.join(ROOT, "weights", "trash_seg.pt"), url=None,
                     note="自己訓練（train_yolo.py）"),
    "edwin":    dict(kind="seg", file=os.path.join(ZOO_DIR, "edwin_yolo11m_seg.pt"),
                     url=[GH.format(repo="Edwinkjohnson/Waste_Analysis_Computer_Vision",
                                    path="best.pt")],
                     note="github.com/Edwinkjohnson/Waste_Analysis_Computer_Vision"),
}


@dataclass
class Det:
    cls: str
    conf: float
    box: np.ndarray                 # xyxy 像素
    mask: Optional[np.ndarray]      # (H,W) bool；只有框的模型為 None
    source: str
    raw: str = ""                   # 原始類別名稱 / 提示詞


# ---------------------------------------------------------------- 下載
def _fetch(url, dst):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dst + ".part", "wb") as fh:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            fh.write(b)
    with open(dst + ".part", "rb") as fh:
        head = fh.read(200)
    if head.startswith(b"version https://git-lfs") or head.lstrip().startswith(b"<"):
        os.remove(dst + ".part")
        raise RuntimeError("拿到的是 Git LFS 指標或網頁，不是權重檔")
    os.replace(dst + ".part", dst)


def download(name):
    z = ZOO[name]
    if z["url"] is None or os.path.exists(z["file"]):
        return z["file"]
    os.makedirs(os.path.dirname(z["file"]), exist_ok=True)
    urls = list(z["url"])
    for u in list(urls):                       # LFS 檔案備援網址
        if "github.com/" in u and "/raw/HEAD/" in u:
            repo, path = u.split("github.com/")[1].split("/raw/HEAD/")
            urls.append(f"https://media.githubusercontent.com/media/{repo}/HEAD/{path}")
    for u in urls:
        try:
            print(f"下載 {name}：{u}")
            _fetch(u, z["file"])
            print("  →", z["file"])
            return z["file"]
        except Exception as e:
            print("  失敗：", e)
    raise RuntimeError(f"{name} 自動下載失敗，請到 {z['note']} 手動下載，存成 {z['file']}")


def available(name):
    z = ZOO[name]
    return os.path.exists(z["file"])


# ---------------------------------------------------------------- 推論
class ZooModel:
    def __init__(self, name, conf=0.3, device=None):
        from ultralytics import YOLO
        self.name, self.conf, self.device = name, conf, device
        self.kind = ZOO[name]["kind"]
        self.model = YOLO(download(name))
        self.mapping = {_n(k): v for k, v in MAPS[name].items()}
        names = [str(v) for v in self.model.names.values()]
        unmapped = [n for n in names if _n(n) not in self.mapping]
        if unmapped:
            print(f"[{name}] 不處理的類別：{unmapped}")

    def predict(self, bgr):
        r = self.model.predict(bgr, conf=self.conf, device=self.device, verbose=False,
                               retina_masks=True, imgsz=640)[0]
        H, W = bgr.shape[:2]
        out = []
        if r.boxes is None:
            return out
        boxes = r.boxes.xyxy.cpu().numpy()
        if len(boxes) == 0:
            return out
        cls = r.boxes.cls.cpu().numpy().astype(int)
        conf = r.boxes.conf.cpu().numpy()
        masks = None
        if getattr(r, "masks", None) is not None:
            masks = r.masks.data.cpu().numpy() > 0.5
            if masks.shape[1:] != (H, W):
                import cv2
                masks = np.stack([cv2.resize(m.astype(np.uint8), (W, H)) > 0 for m in masks])
        for i in range(len(boxes)):
            raw = str(r.names[int(cls[i])])
            c = self.mapping.get(_n(raw))
            if c is None:
                continue
            out.append(Det(c, float(conf[i]), boxes[i], None if masks is None else masks[i],
                           self.name, raw))
        return out


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


class Ensemble:
    """多個模型一起判斷：同一物體（框 IoU > 0.5）的偵測合併，
    類別依「信心 × 相對可信度」加總投票（相對可信度 = 該模型此類 AP ÷ 此類最好的 AP）；
    輪廓優先用有輪廓的模型。
    可信度來自 compare_models.py 寫出的 config/model_trust.json（各類 AP50）。"""

    def __init__(self, names, conf=0.3, device=None, trust=None):
        self.models = [ZooModel(n, conf, device) for n in names]
        self.trust = trust or {}
        self.conf = conf                                 # 打折後低於此值的結果不輸出

    def w(self, model, cls):
        if model in self.trust:                          # 評估過：沒有這類就是 0
            return self.trust[model].get(cls, 0.0)
        return 0.3                                       # 完全沒評估過的模型給中等權重

    def rel(self, model, cls):
        """相對可信度：該模型在此類的 AP ÷ 所有模型在此類的最高 AP（0～1）。"""
        best = max(self.w(m.name, cls) for m in self.models)
        return self.w(model, cls) / best if best > 0 else 0.0

    def predict(self, bgr):
        dets = [d for m in self.models for d in m.predict(bgr)]
        dets.sort(key=lambda d: -d.conf)
        groups = []
        for d in dets:
            for g in groups:
                if box_iou(g[0].box, d.box) > 0.5:
                    g.append(d)
                    break
            else:
                groups.append([d])
        out = []
        for g in groups:
            score = {}
            for d in g:
                # 用相對可信度投票：沒有某類別、或在某類較弱的模型，蓋不過該類最強的模型
                score[d.cls] = score.get(d.cls, 0.0) + d.conf * self.rel(d.source, d.cls)
            cls = max(score, key=score.get)
            best = max((d for d in g if d.cls == cls), key=lambda d: d.conf)
            mask_src = max((d for d in g if d.mask is not None), key=lambda d: d.conf,
                           default=None)
            # 輸出信心依相對可信度打折：可信度低的模型單獨看到的東西，信心會很低而被濾掉
            conf = min(1.0, max(d.conf * self.rel(d.source, cls) for d in g if d.cls == cls))
            if conf < self.conf:
                continue
            out.append(Det(cls, conf, best.box, None if mask_src is None else mask_src.mask,
                           "+".join(sorted({d.source for d in g})), best.raw))
        return out


def load_detector(spec, conf=0.3, device=None):
    """spec：'own'、'edwin'，或用 + 串接多個做集成，例如 'own+edwin'。"""
    import json
    names = spec.split("+")
    if len(names) == 1:
        return ZooModel(names[0], conf, device)
    trust_path = os.path.join(ROOT, "config", "model_trust.json")
    trust = None
    if os.path.exists(trust_path):
        with open(trust_path, encoding="utf-8") as fh:
            trust = json.load(fh)
    return Ensemble(names, conf, device, trust)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "download", "predict"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--conf", type=float, default=0.3)
    a = ap.parse_args()
    if a.cmd == "list":
        for k, z in ZOO.items():
            ok = "✓" if available(k) else "未下載"
            print(f"{k:10s} {z['kind']:6s} {ok:6s} {z['note']}")
    elif a.cmd == "download":
        names = list(ZOO) if a.args in ([], ["all"]) else a.args
        for n in names:
            try:
                download(n)
            except Exception as e:
                print("⚠", e)
    elif a.cmd == "predict":
        import glob

        import cv2
        spec, folder = a.args
        det = load_detector(spec, a.conf)
        out = os.path.join(ROOT, "out", f"predict_{spec.replace('+', '_')}")
        os.makedirs(out, exist_ok=True)
        files = sorted(f for f in glob.glob(os.path.join(folder, "*"))
                       if f.lower().endswith((".jpg", ".jpeg", ".png")))
        for f in files:
            img = cv2.imread(f)
            vis = draw_dets(img, det.predict(img))
            cv2.imwrite(os.path.join(out, os.path.basename(f)), vis)
        print(f"{len(files)} 張 → {out}")


# BGR，各類用容易分辨的鮮明顏色
COLORS = {"paper": (0, 140, 255), "paper_container": (0, 230, 255), "plastic": (255, 120, 0),
          "metal": (255, 0, 200), "glass": (80, 220, 0), "general": (160, 160, 160),
          "food_waste": (0, 100, 0)}


def draw_dets(img, dets):
    import cv2
    vis = img.copy()
    scale = max(0.9, min(1.4, img.shape[1] / 700))      # 小圖也要看得清楚
    for d in dets:
        col = COLORS.get(d.cls, (255, 255, 255))
        if d.mask is not None:
            m = d.mask
            vis[m] = (0.55 * vis[m] + 0.45 * np.array(col)).astype(np.uint8)
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cs, -1, col, max(2, int(3 * scale)))
        x1, y1, x2, y2 = map(int, d.box)
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, max(1, int(2 * scale)))
        text = f"{d.cls} {d.conf:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, 2)
        ty = max(th + 6, y1)
        cv2.rectangle(vis, (x1, ty - th - 6), (x1 + tw + 6, ty), col, -1)
        cv2.putText(vis, text, (x1 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale,
                    (0, 0, 0), 2, cv2.LINE_AA)
    return vis


if __name__ == "__main__":
    sys.exit(main())
