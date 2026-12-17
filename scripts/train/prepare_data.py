"""
一次補齊真實世界訓練資料（全部是實拍照片，沒有模擬）
====================================================
把下列資料集下載、對應成臺灣 7 類，合併到 datasets/trash_tw/：

  來源               內容                                     補強類別                 大小
  taco               TACO 官方 1500 張（戶外/室內實拍）        全部                     ~0.3 GB
  taco_unofficial    TACO 社群標註約 3700 張                  全部                     ~0.8 GB
  zerowaste          ZeroWaste-f 回收廠輸送帶（CC BY-NC 4.0）  紙類、塑膠、金屬         7.5 GB
  openimages         Open Images V7 分割標註（只抓需要的類別）   金屬罐、塑膠袋、廚餘、衛生紙

    python scripts/train/prepare_data.py                        # 全部（約 10 GB，數小時）
    python scripts/train/prepare_data.py --skip zerowaste       # 跳過最大的 ZeroWaste
    python scripts/train/prepare_data.py --only openimages      # 只跑指定來源
    python scripts/train/prepare_data.py --stats                # 只看目前各類數量

可中斷後重跑，已完成的會略過。需要：.venv/bin/pip install fiftyone（Open Images 用）
（COCO 2017 試過，但含碗、杯子的圖都被排除，加入 0 張，已移除。）
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import zipfile
from collections import Counter, defaultdict
from types import SimpleNamespace

import cv2
import numpy as np

from eco_robot.paths import ROOT
from eco_robot.vision.trash_classes import (
    CLASS_ZH,
    CLASSES,
    DATASET_DIR,
    ZEROWASTE_MAP,
    coco_polygon_to_yolo,
    split_of,
    write_data_yaml,
    yolo_line,
)

CACHE = os.path.join(ROOT, "datasets", "_cache")

# ---------------------------------------------------------------- 類別對應
# Open Images V7（有分割標註的類別名稱）→ 臺灣分類
OPENIMAGES_MAP = {
    "Tin can": "metal",
    "Plastic bag": "plastic",
    "Paper towel": "general", "Toilet paper": "general",
    "Banana": "food_waste", "Apple": "food_waste", "Orange": "food_waste",
    "Lemon": "food_waste", "Grapefruit": "food_waste", "Pear": "food_waste",
    "Peach": "food_waste", "Strawberry": "food_waste", "Tomato": "food_waste",
    "Potato": "food_waste", "Carrot": "food_waste", "Broccoli": "food_waste",
}
# 這些物體若出現在同一張圖卻沒有標成我們的類別，模型會學成「背景」→ 整張圖不用
OPENIMAGES_CONFLICT = {"Bottle", "Coffee cup", "Mug", "Wine glass", "Beer", "Drink",
                       "Juice", "Box", "Cocktail", "Wine"}

ZEROWASTE_URLS = [
    "https://zenodo.org/records/6412647/files/zerowaste-f-final.zip?download=1",
    "https://zenodo.org/api/records/6412647/files/zerowaste-f-final.zip/content",
]
ZEROWASTE_PASSWORD = "UP#1VuX409z4"     # 公布於 Zenodo 資料頁


# ---------------------------------------------------------------- 共用
def ensure_dirs():
    for sub in ("images", "labels"):
        for split in ("train", "val"):
            os.makedirs(os.path.join(DATASET_DIR, sub, split), exist_ok=True)


def write_sample(stem, src_image, lines):
    """複製影像並寫標註；已存在就略過。回傳是否新寫入。"""
    split = split_of(stem)
    ext = os.path.splitext(src_image)[1].lower() or ".jpg"
    dst = os.path.join(DATASET_DIR, "images", split, stem + ext)
    lab = os.path.join(DATASET_DIR, "labels", split, stem + ".txt")
    if os.path.exists(dst) and os.path.exists(lab):
        return False
    shutil.copy(src_image, dst)
    with open(lab, "w") as fh:
        fh.write("\n".join(lines))
    return True


def mask_to_polygon(mask, bbox_rel):
    """FiftyOne 實例遮罩（bbox 範圍內）→ 正規化多邊形 (N,2)，失敗回傳 None。"""
    m = (np.asarray(mask) > 0).astype(np.uint8)
    if m.sum() < 16:
        return None
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(float)
    if len(c) < 3:
        return None
    c = cv2.approxPolyDP(c.astype(np.float32), 1.0, True).reshape(-1, 2).astype(float) \
        if len(c) > 60 else c
    bx, by, bw, bh = bbox_rel
    mh, mw = m.shape
    pts = np.stack([bx + (c[:, 0] + 0.5) / mw * bw, by + (c[:, 1] + 0.5) / mh * bh], 1)
    return np.clip(pts, 0, 1) if len(pts) >= 3 else None


def download(urls, path):
    """用系統的 curl 下載（可續傳、跟隨轉址）；Zenodo 會擋 Python 內建的下載。"""
    if os.path.exists(path):
        return path
    tmp = path + ".part"
    last_err = None
    for url in urls:
        print(f"下載 {url}\n  → {path}")
        r = subprocess.run(["curl", "-L", "--fail", "-C", "-", "--retry", "5", "--retry-delay", "5",
                            "-A", "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/605.1.15",
                            "-o", tmp, url])
        if r.returncode == 0:
            os.rename(tmp, path)
            return path
        last_err = f"curl 結束碼 {r.returncode}"
        if r.returncode == 33 and os.path.exists(tmp):     # 不支援續傳 → 刪掉重來
            os.remove(tmp)
    raise RuntimeError(f"下載失敗（{last_err}）。可用瀏覽器手動下載 {urls[0]}，"
                       f"存成 {path} 後重跑。")


# ---------------------------------------------------------------- 來源：TACO
def source_taco(unofficial):
    import download_taco
    download_taco.main(SimpleNamespace(unofficial=unofficial, full_res=False, workers=8))


# ---------------------------------------------------------------- 來源：ZeroWaste-f
def source_zerowaste(max_images):
    zdir = os.path.join(CACHE, "zerowaste")
    os.makedirs(zdir, exist_ok=True)
    zpath = download(ZEROWASTE_URLS, os.path.join(zdir, "zerowaste-f-final.zip"))
    out = os.path.join(zdir, "extracted")
    if not os.path.isdir(out) or not os.listdir(out):
        print("解壓縮 ZeroWaste（有密碼）...")
        os.makedirs(out, exist_ok=True)
        r = subprocess.run(["unzip", "-q", "-o", "-P", ZEROWASTE_PASSWORD, zpath, "-d", out])
        if r.returncode not in (0, 1):
            with zipfile.ZipFile(zpath) as z:          # 退回 Python 解壓
                z.extractall(out, pwd=ZEROWASTE_PASSWORD.encode())
    # 結構未固定：找所有 COCO 格式的 json
    added = 0
    for jp in sorted(glob.glob(os.path.join(out, "**", "*.json"), recursive=True)):
        try:
            with open(jp, encoding="utf-8") as fh:
                coco = json.load(fh)
        except Exception:
            continue
        if not isinstance(coco, dict) or not {"images", "annotations", "categories"} <= set(coco):
            continue
        cat = {c["id"]: c["name"].lower().replace(" ", "_").replace("-", "_")
               for c in coco["categories"]}
        anns = defaultdict(list)
        for a in coco["annotations"]:
            cls = ZEROWASTE_MAP.get(cat.get(a["category_id"], ""))
            if cls:
                anns[a["image_id"]].append((CLASSES.index(cls), a))
        index = {os.path.basename(p): p for p in glob.glob(
            os.path.join(os.path.dirname(jp), "**", "*.*"), recursive=True)
            if p.lower().endswith((".png", ".jpg", ".jpeg"))}
        tag = os.path.basename(os.path.dirname(jp))
        for img in coco["images"]:
            if added >= max_images:
                break
            if img["id"] not in anns:
                continue
            src = index.get(os.path.basename(img["file_name"]))
            if src is None:
                continue
            lines = []
            for ci, a in anns[img["id"]]:
                poly = coco_polygon_to_yolo(a.get("segmentation"), img["width"], img["height"])
                if poly is not None:
                    lines.append(yolo_line(ci, poly))
            stem = f"zw_{tag}_{os.path.splitext(os.path.basename(img['file_name']))[0]}"
            if lines and write_sample(stem, src, lines):
                added += 1
        print(f"  {jp}：累計加入 {added} 張")
    print(f"ZeroWaste 完成，加入 {added} 張（上限 {max_images}）")


# ---------------------------------------------------------------- 來源：FiftyOne（Open Images）
def _need_fiftyone():
    try:
        import fiftyone  # noqa: F401
        import fiftyone.zoo  # noqa: F401
    except ImportError:
        raise SystemExit("Open Images 需要 FiftyOne：.venv/bin/pip install fiftyone")


def _seg_field(ds):
    import fiftyone as fo
    schema = ds.get_field_schema()
    for name in ("segmentations", "ground_truth", "detections"):
        f = schema.get(name)
        if f is not None and getattr(f, "document_type", None) is fo.Detections:
            return name
    for name, f in schema.items():
        if getattr(f, "document_type", None) is fo.Detections:
            return name
    raise RuntimeError(f"找不到分割欄位：{list(schema)}")


def _import_fiftyone(ds, mapping, conflict, prefix, per_class_max):
    field = _seg_field(ds)
    count, added = Counter(), 0
    for s in ds.iter_samples(progress=True):
        dets = s[field].detections if s[field] is not None else []
        labels = {d.label for d in dets}
        if labels & conflict:
            continue
        lines, cls_here = [], []
        for d in dets:
            cls = mapping.get(d.label)
            mask = getattr(d, "mask", None)
            if mask is None and getattr(d, "mask_path", None):     # 新版 FiftyOne 遮罩存檔案
                mask = cv2.imread(d.mask_path, cv2.IMREAD_GRAYSCALE)
            if cls is None or mask is None:
                continue
            poly = mask_to_polygon(mask, d.bounding_box)
            if poly is not None:
                ci = CLASSES.index(cls)
                lines.append(yolo_line(ci, poly))
                cls_here.append(cls)
        if not lines or all(count[c] >= per_class_max for c in cls_here):
            continue
        stem = f"{prefix}_{os.path.splitext(os.path.basename(s.filepath))[0]}"
        if write_sample(stem, s.filepath, lines):
            added += 1
            count.update(cls_here)
    print(f"{prefix} 加入 {added} 張：", dict(count))


def source_openimages(max_samples, per_class_max):
    _need_fiftyone()
    import fiftyone.zoo as foz
    try:
        from fiftyone.utils.openimages import get_segmentation_classes as segcls
    except ImportError:
        from fiftyone.utils.openimages import get_classes as segcls
    try:
        available = set(segcls("v7"))
    except Exception:
        available = set(OPENIMAGES_MAP)
    classes = [c for c in OPENIMAGES_MAP if c in available]
    missing = sorted(set(OPENIMAGES_MAP) - set(classes))
    if missing:
        print("Open Images 沒有分割標註而略過：", missing)
    for split in ("train",):          # 只用訓練部分；train/val 由本專案自己分
        ds = foz.load_zoo_dataset("open-images-v7", split=split, label_types=["segmentations"],
                                  classes=classes, max_samples=max_samples, shuffle=True,
                                  seed=0, dataset_name=f"trash-oi-{split}")
        _import_fiftyone(ds, OPENIMAGES_MAP, OPENIMAGES_CONFLICT, f"oi{split[0]}", per_class_max)


# ---------------------------------------------------------------- 統計
def source_tag(name):
    for pre, tag in (("taco_o_", "taco"), ("taco_u_", "taco_u"), ("zw_", "zw"), ("oi", "oi"),
                     ("own", "own")):
        if name.startswith(pre):
            return tag
    return name.split("_")[0]


def stats():
    inst, imgs, by_src = Counter(), Counter(), defaultdict(Counter)
    for split in ("train", "val"):
        for lp in glob.glob(os.path.join(DATASET_DIR, "labels", split, "*.txt")):
            src = source_tag(os.path.basename(lp))
            seen = set()
            with open(lp) as fh:
                for line in fh:
                    if line.strip():
                        c = CLASSES[int(line.split()[0])]
                        inst[c] += 1
                        by_src[src][c] += 1
                        seen.add(c)
            imgs.update(seen)
    n_img = {s: len(glob.glob(os.path.join(DATASET_DIR, "images", s, "*"))) for s in ("train", "val")}
    print(f"\n資料集 {DATASET_DIR}\n影像：train {n_img['train']}、val {n_img['val']}\n")
    srcs = sorted(by_src)
    print(f"{'class':16s}{'objects':>8s}{'images':>8s}  " + "".join(f"{s:>8s}" for s in srcs))
    for c in CLASSES:
        flag = "  ⚠ 偏少" if inst[c] < 300 else ""
        print(f"{c:16s}{inst[c]:8d}{imgs[c]:8d}  "
              + "".join(f"{by_src[s][c]:8d}" for s in srcs) + f"  {CLASS_ZH[c]}{flag}")
    print("\n（taco=TACO 官方、taco_u=社群、zw=ZeroWaste、oi=Open Images、own=自己拍的）")
    weak = [CLASS_ZH[c] for c in CLASSES if inst[c] < 300]
    if weak:
        print("偏少的類別：" + "、".join(weak) + "。建議用自己的相機補拍這些類別（README 第 5 節）。")


def main(a):
    ensure_dirs()
    order = ["taco", "taco_unofficial", "openimages", "zerowaste"]
    todo = [s for s in (a.only or order) if s not in (a.skip or [])]
    for src in todo:
        print(f"\n========== {src} ==========")
        try:
            if src == "taco":
                source_taco(False)
            elif src == "taco_unofficial":
                source_taco(True)
            elif src == "zerowaste":
                source_zerowaste(a.zerowaste_max)
            elif src == "openimages":
                source_openimages(a.oi_max, a.per_class_max)
        except SystemExit:
            raise
        except Exception as e:                       # 一個來源失敗不影響其他
            print(f"⚠ {src} 失敗：{e}\n  可稍後用  python scripts/train/prepare_data.py --only {src}  重試")
    write_data_yaml()
    stats()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    srcs = ["taco", "taco_unofficial", "openimages", "zerowaste"]
    ap.add_argument("--only", nargs="+", choices=srcs)
    ap.add_argument("--skip", nargs="+", choices=srcs)
    ap.add_argument("--stats", action="store_true", help="只顯示目前各類數量")
    ap.add_argument("--zerowaste-max", type=int, default=1500,
                    help="ZeroWaste 最多取幾張（輸送帶場景，太多會蓋過桌面場景）")
    ap.add_argument("--oi-max", type=int, default=1500, help="Open Images 每個 split 最多下載幾張")
    ap.add_argument("--per-class-max", type=int, default=800,
                    help="Open Images 每類最多加入幾個物體，避免某類過多")
    a = ap.parse_args()
    if a.stats:
        stats()
    else:
        main(a)
