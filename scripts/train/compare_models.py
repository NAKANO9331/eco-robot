"""
比較各模型在「可回收物」上的表現，挑出最適合你的組合
====================================================
用同一批有標註的照片，算每個模型、每一類的 AP50（以框計，只有框的模型也能公平比較），
以及每張圖的推論時間。結果寫到 config/model_trust.json，集成模式會用它當各模型的可信度。

    python scripts/train/compare_models.py                                   # 預設：資料集驗證集隨機 300 張
    python scripts/train/compare_models.py --models own edwin own+edwin
    python scripts/train/compare_models.py --data my_test                    # 用自己拍、自己標的照片（最準）
    python scripts/train/compare_models.py --photos test_photos              # 另外輸出並排比較圖（不需標註）

--data 資料夾格式：images/*.jpg 與 labels/*.txt（YOLO 格式，類別順序同 trash_classes.py），
或直接給 datasets/trash_tw 這種含 images/val、labels/val 的資料夾。

注意：預設驗證集和 own 模型的訓練資料來自同一批來源，own 會占便宜；
最公平的是用你自己的場景拍 30～50 張、標註後當 --data。
"""
import argparse
import glob
import json
import os
import random
import time

import cv2
import numpy as np

from eco_robot.vision.model_zoo import RECYCLABLE, ROOT, ZOO, box_iou, draw_dets, load_detector
from eco_robot.vision.trash_classes import CLASS_ZH, CLASSES, DATASET_DIR


def find_split(data):
    for sub in ("val", ""):
        ims = os.path.join(data, "images", sub)
        if os.path.isdir(ims) and glob.glob(os.path.join(ims, "*")):
            return ims, os.path.join(data, "labels", sub)
    raise SystemExit(f"{data} 中找不到 images/ 或 images/val/")


def load_gt(label_path, W, H):
    gts = []
    if not os.path.exists(label_path):
        return gts
    with open(label_path) as fh:
        for line in fh:
            v = line.split()
            if len(v) < 5:
                continue
            c = int(v[0])
            pts = np.array(v[1:], float)
            if len(pts) == 4:                                   # 框格式 cx cy w h
                cx, cy, w, h = pts
                box = [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]
            else:                                               # 多邊形
                p = pts.reshape(-1, 2) * (W, H)
                box = [*p.min(0), *p.max(0)]
            gts.append((CLASSES[c], np.array(box)))
    return gts


def ap50(preds, gts_by_img, cls):
    """VOC 全點插值 AP。preds: [(img, conf, box)]；gts_by_img: {img: [box]}。"""
    n_gt = sum(len(v) for v in gts_by_img.values())
    if n_gt == 0:
        return None
    used = {k: np.zeros(len(v), bool) for k, v in gts_by_img.items()}
    tp = []
    for img, conf, box in sorted(preds, key=lambda p: -p[1]):
        g = gts_by_img.get(img, [])
        ious = [box_iou(box, b) for b in g]
        j = int(np.argmax(ious)) if ious else -1
        if j >= 0 and ious[j] >= 0.5 and not used[img][j]:
            used[img][j] = True
            tp.append(1)
        else:
            tp.append(0)
    if not tp:
        return 0.0
    tp = np.array(tp)
    ctp = np.cumsum(tp)
    rec = ctp / n_gt
    prec = ctp / np.arange(1, len(tp) + 1)
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[1], prec, [0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.nonzero(mrec[1:] != mrec[:-1])[0]
    return float(((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]).sum())


def evaluate(spec, files, lab_dir, conf, device):
    det = load_detector(spec, conf, device)
    preds = {c: [] for c in CLASSES}
    gts = {c: {} for c in CLASSES}
    t_total = 0.0
    for i, f in enumerate(files):
        img = cv2.imread(f)
        H, W = img.shape[:2]
        stem = os.path.splitext(os.path.basename(f))[0]
        for c, b in load_gt(os.path.join(lab_dir, stem + ".txt"), W, H):
            gts[c].setdefault(i, []).append(b)
        t = time.time()
        dets = det.predict(img)
        t_total += time.time() - t
        for d in dets:
            preds[d.cls].append((i, d.conf, d.box))
    for c in CLASSES:                                           # 讓沒有 GT 的影像也有空清單
        for i in range(len(files)):
            gts[c].setdefault(i, [])
    res = {c: ap50(preds[c], gts[c], c) for c in CLASSES}
    res["_ms"] = 1000 * t_total / max(1, len(files))
    return res


def side_by_side(specs, folder, conf, device):
    files = sorted(f for f in glob.glob(os.path.join(folder, "*"))
                   if f.lower().endswith((".jpg", ".jpeg", ".png")))
    out = os.path.join(ROOT, "out", "compare")
    os.makedirs(out, exist_ok=True)
    dets = {}
    for s in specs:
        try:
            dets[s] = load_detector(s, conf, device)
        except Exception as e:
            print(f"  ⚠ 並排圖略過 {s}：{e}")
    specs = list(dets)
    for f in files:
        img = cv2.imread(f)
        h = 360
        tiles = []
        for s in specs:
            v = draw_dets(img, dets[s].predict(img))
            v = cv2.resize(v, (int(v.shape[1] * h / v.shape[0]), h))
            cv2.putText(v, s, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            tiles.append(v)
        cv2.imwrite(os.path.join(out, os.path.basename(f)), np.hstack(tiles))
    print(f"並排比較圖 {len(files)} 張 → {out}")


def write_trust(path, results):
    trust = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            trust = json.load(fh)
    for s, r in results.items():
        if "+" not in s:
            trust[s] = {c: round(r[c], 4) for c in CLASSES if r[c] is not None}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(trust, fh, indent=1, ensure_ascii=False)


def main(a):
    ims, labs = find_split(a.data)
    files = sorted(f for f in glob.glob(os.path.join(ims, "*"))
                   if f.lower().endswith((".jpg", ".jpeg", ".png")))
    random.Random(0).shuffle(files)
    files = files[:a.max]
    print(f"評估資料：{ims}（{len(files)} 張）")
    results = {}
    trust_path = os.path.join(ROOT, "config", "model_trust.json")
    # 先評估單一模型、寫出可信度，集成模式才用得到
    for spec in sorted(a.models, key=lambda s: "+" in s):
        if "+" in spec:
            write_trust(trust_path, results)
        try:
            print(f"\n→ {spec}")
            results[spec] = evaluate(spec, files, labs, a.conf, a.device)
        except Exception as e:
            print(f"  ⚠ {spec} 無法評估：{e}")
    write_trust(trust_path, results)

    show = RECYCLABLE + (["general", "food_waste"] if a.all_classes else [])
    print(f"\n各類 AP50（框，IoU≥0.5）　評估 {len(files)} 張")
    head = f"{'model':22s}" + "".join(f"{c[:9]:>10s}" for c in show) + f"{'可回收平均':>10s}{'ms/張':>8s}"
    print(head)
    for spec, r in results.items():
        vals = [r[c] for c in RECYCLABLE if r[c] is not None]
        mean = np.mean(vals) if vals else float("nan")
        print(f"{spec:22s}" + "".join(f"{r[c]:10.3f}" if r[c] is not None else f"{'-':>10s}"
                                       for c in show) + f"{mean:10.3f}{r['_ms']:8.0f}")
    print("（" + "、".join(f"{c}={CLASS_ZH[c]}" for c in show) + "）")

    # 每類最好的模型
    print("\n每一類表現最好的單一模型：")
    singles = {s: r for s, r in results.items() if "+" not in s}
    for c in RECYCLABLE:
        cands = [(r[c], s) for s, r in singles.items() if r[c] is not None]
        if cands:
            v, s = max(cands)
            print(f"  {CLASS_ZH[c]:6s} → {s}（{v:.3f}）")

    print(f"\n各模型可信度已寫入 {trust_path}（集成模式 own+edwin 會用到）")

    if a.photos:
        side_by_side(a.models, a.photos, a.conf, a.device)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+",
                    default=["own", "edwin", "own+edwin"],
                    help=f"可用：{', '.join(ZOO)}；用 + 組成集成")
    ap.add_argument("--data", default=DATASET_DIR)
    ap.add_argument("--max", type=int, default=300, help="最多評估幾張")
    ap.add_argument("--conf", type=float, default=0.1, help="評估用低門檻，AP 才算得完整")
    ap.add_argument("--device", default=None)
    ap.add_argument("--photos", default=None, help="額外輸出並排比較圖的照片資料夾")
    ap.add_argument("--all-classes", action="store_true", help="也顯示一般垃圾、廚餘")
    main(ap.parse_args())
