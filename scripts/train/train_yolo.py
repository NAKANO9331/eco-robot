"""
以真實垃圾影像訓練 YOLOv8 分割模型，最佳權重複製到 weights/trash_seg.pt

    python scripts/train/train_yolo.py                       # 預設 yolov8n-seg、100 epochs、自動選 GPU/MPS/CPU
    python scripts/train/train_yolo.py --model yolov8s-seg.pt --epochs 150
    python scripts/train/train_yolo.py --resume              # 從上次中斷處繼續
    python scripts/train/train_yolo.py --no-balance          # 不做少數類別加權取樣

資料先用 prepare_data.py / convert_coco.py 準備到 datasets/trash_tw/。

類別不平衡處理（Repeat Factor Sampling，LVIS 論文的做法）：
含少數類別的影像在訓練集中重複出現。類別 c 的重複係數 r_c = max(1, sqrt(t / f_c))，
f_c = 含該類的影像比例；每張影像取其所含類別中最大的 r_c（上限 --rfs-max）。
重複的影像以符號連結放在 images/train_rep/，不佔額外空間；驗證集不動。
"""
import argparse
import glob
import math
import os
import random
import shutil
from collections import Counter

from ultralytics import YOLO

from eco_robot.paths import ROOT, WEIGHTS
from eco_robot.vision.trash_classes import CLASS_ZH, CLASSES, DATASET_DIR


def auto_device():
    import torch
    if torch.cuda.is_available():
        return "0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def build_balanced(t=0.3, r_max=4.0, seed=0):
    """建立少數類別加權的訓練清單，回傳 data yaml 路徑。"""
    img_dir = os.path.join(DATASET_DIR, "images", "train")
    lab_dir = os.path.join(DATASET_DIR, "labels", "train")
    rep_img = os.path.join(DATASET_DIR, "images", "train_rep")
    rep_lab = os.path.join(DATASET_DIR, "labels", "train_rep")
    for d in (rep_img, rep_lab):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
    for cache in glob.glob(os.path.join(DATASET_DIR, "labels", "train_rep*.cache")):
        os.remove(cache)

    items = []
    for ip in sorted(glob.glob(os.path.join(img_dir, "*"))):
        stem = os.path.splitext(os.path.basename(ip))[0]
        lp = os.path.join(lab_dir, stem + ".txt")
        if not os.path.exists(lp):
            continue
        with open(lp) as fh:
            cls = [int(l.split()[0]) for l in fh if l.strip()]
        if cls:
            items.append((ip, lp, cls))
    n = len(items)
    img_count = Counter(c for _, _, cls in items for c in set(cls))
    r_c = {c: max(1.0, math.sqrt(t / (img_count[c] / n))) for c in img_count}

    rng = random.Random(seed)
    before, after, extra = Counter(), Counter(), 0
    for ip, lp, cls in items:
        r = min(r_max, max(r_c[c] for c in cls))
        reps = int(r) + (rng.random() < r - int(r))
        before.update(cls)
        after.update(cls * reps)
        stem, ext = os.path.splitext(os.path.basename(ip))
        for k in range(1, reps):
            os.symlink(os.path.abspath(ip), os.path.join(rep_img, f"{stem}_r{k}{ext}"))
            os.symlink(os.path.abspath(lp), os.path.join(rep_lab, f"{stem}_r{k}.txt"))
            extra += 1

    print(f"少數類別加權取樣：{n} 張 + 重複 {extra} 張")
    print(f"  {'class':16s}{'原物體數':>10s}{'加權後':>10s}{'重複係數':>10s}")
    for i, c in enumerate(CLASSES):
        print(f"  {c:16s}{before[i]:10d}{after[i]:10d}{r_c.get(i, 1.0):10.2f}  {CLASS_ZH[c]}")
    path = os.path.join(DATASET_DIR, "data_balanced.yaml")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"path: {DATASET_DIR}\ntrain:\n  - images/train\n  - images/train_rep\nval: images/val\n")
        fh.write("names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    return path


def main(a):
    data = os.path.join(DATASET_DIR, "data.yaml")
    if not os.path.exists(data):
        raise SystemExit("找不到資料集，請先執行  python scripts/train/prepare_data.py")
    train_data = data if a.no_balance or a.resume else build_balanced(a.rfs_t, a.rfs_max)
    device = a.device or auto_device()
    os.chdir(ROOT)                        # 預訓練權重下載到專案資料夾
    run_dir = os.path.join(ROOT, "runs", "trash_seg")
    if a.resume:
        model = YOLO(os.path.join(run_dir, "weights", "last.pt"))
        model.train(resume=True)
    else:
        model = YOLO(a.model)
        model.train(data=train_data, imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, device=device,
                    workers=a.workers, project=os.path.join(ROOT, "runs"), name="trash_seg",
                    exist_ok=True, patience=30, plots=True,
                    # 固定相機斜向下看桌面：可左右翻轉，旋轉幅度小
                    fliplr=0.5, flipud=0.1, degrees=10, scale=0.5,
                    hsv_h=0.015, hsv_s=0.6, hsv_v=0.4, mosaic=1.0, copy_paste=0.3)
    best = os.path.join(run_dir, "weights", "best.pt")
    dst = os.path.join(WEIGHTS, "trash_seg.pt")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy(best, dst)
    m = YOLO(dst).val(data=data, imgsz=a.imgsz, device=device, workers=a.workers, verbose=True)
    print(f"遮罩 mAP50={m.seg.map50:.3f}  mAP50-95={m.seg.map:.3f}  → {dst}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8n-seg.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default=None, help="0 / mps / cpu；預設自動")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-balance", action="store_true", help="不做少數類別加權取樣")
    ap.add_argument("--rfs-t", type=float, default=0.3, help="加權門檻：含該類影像比例低於此值才重複")
    ap.add_argument("--rfs-max", type=float, default=4.0, help="單張影像最多重複幾次")
    main(ap.parse_args())
