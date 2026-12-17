"""
把任何 COCO 分割格式的真實資料集轉進 datasets/trash_tw/（臺灣 7 類）
==================================================================
適用：
  * ZeroWaste（回收廠輸送帶實拍，紙板／軟塑膠／硬塑膠／金屬）
        https://github.com/dbash/zerowaste   （Zenodo 下載 zerowaste-f）
        python convert_coco.py --json zerowaste-f/train/labels.json \
               --images zerowaste-f/train/data --preset zerowaste --prefix zw
  * 你自己用固定相機拍、在 CVAT / Label Studio / Roboflow 標註後匯出的 COCO 檔
    （類別直接用 paper、metal… 或 紙類、金屬類…）
        python convert_coco.py --json my_labels.json --images captures/ --preset same --prefix own

--split 不給時依檔名自動分 train/val（85/15）。
"""
import argparse
import json
import os
import shutil
from collections import Counter

from eco_robot.vision.trash_classes import CLASSES, DATASET_DIR, PRESETS, coco_polygon_to_yolo, split_of, write_data_yaml, yolo_line


def main(a):
    mapping = PRESETS[a.preset]
    with open(a.json, encoding="utf-8") as fh:
        coco = json.load(fh)
    cat = {c["id"]: c["name"] for c in coco["categories"]}
    anns = {}
    for ann in coco["annotations"]:
        cls = mapping.get(cat[ann["category_id"]])
        if cls is not None:
            anns.setdefault(ann["image_id"], []).append((CLASSES.index(cls), ann))
    stats, missing = Counter(), 0
    for img in coco["images"]:
        if img["id"] not in anns:
            continue
        src = os.path.join(a.images, img["file_name"])
        if not os.path.exists(src):
            src = os.path.join(a.images, os.path.basename(img["file_name"]))
        if not os.path.exists(src):
            missing += 1
            continue
        stem = f"{a.prefix}_{os.path.splitext(os.path.basename(img['file_name']))[0]}"
        split = a.split or split_of(stem)
        lines = []
        for ci, ann in anns[img["id"]]:
            poly = coco_polygon_to_yolo(ann.get("segmentation"), img["width"], img["height"])
            if poly is not None:
                lines.append(yolo_line(ci, poly))
                stats[CLASSES[ci]] += 1
        if not lines:
            continue
        for sub in ("images", "labels"):
            os.makedirs(os.path.join(DATASET_DIR, sub, split), exist_ok=True)
        shutil.copy(src, os.path.join(DATASET_DIR, "images", split,
                                      stem + os.path.splitext(src)[1].lower()))
        with open(os.path.join(DATASET_DIR, "labels", split, stem + ".txt"), "w") as fh:
            fh.write("\n".join(lines))
    write_data_yaml()
    print("各類標註數：", dict(stats))
    if missing:
        print(f"找不到影像檔 {missing} 張，請確認 --images 路徑")
    unused = sorted({n for n in cat.values() if n not in mapping})
    if unused:
        print("未對應而略過的類別：", unused)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, help="COCO 標註檔")
    ap.add_argument("--images", required=True, help="影像資料夾")
    ap.add_argument("--preset", choices=list(PRESETS), required=True)
    ap.add_argument("--prefix", required=True, help="輸出檔名前綴，避免不同資料集撞名")
    ap.add_argument("--split", choices=["train", "val"], default=None)
    main(ap.parse_args())
