"""
臺灣垃圾分類類別與真實資料集的類別對應
======================================
依環境部「垃圾強制分類」：一般垃圾、廚餘、資源回收物三大類；資源回收物再分為
紙類、紙容器（鋁箔包、紙杯、紙餐盒，須與紙類分開回收）、塑膠類、金屬類、玻璃類。

乾電池、照明光源、家電等需單獨回收，桌面分揀不處理，資料集中直接略過。
"""
import os

import numpy as np

from eco_robot.paths import ROOT

# YOLO 類別順序（訓練後不可再更動）
CLASSES = ["paper", "paper_container", "plastic", "metal", "glass", "general", "food_waste"]
CLASS_ZH = {"paper": "紙類", "paper_container": "紙容器", "plastic": "塑膠類",
            "metal": "金屬類", "glass": "玻璃類", "general": "一般垃圾", "food_waste": "廚餘"}

# ---------------------------------------------------------------- TACO（60 類 → 臺灣 7 類）
# 依據：環境部公告應回收項目、新北市／臺中市環保局分類說明
TACO_MAP = {
    # 紙類
    "Toilet tube": "paper", "Other carton": "paper", "Egg carton": "paper",
    "Corrugated carton": "paper", "Magazine paper": "paper", "Wrapping paper": "paper",
    "Normal paper": "paper", "Paper bag": "paper",
    # 紙容器（有 PE 淋膜，與紙類分開）
    "Drink carton": "paper_container", "Meal carton": "paper_container",
    "Paper cup": "paper_container", "Pizza box": "paper_container",
    # 塑膠類（含乾淨的塑膠袋、包裝用保麗龍）
    "Other plastic bottle": "plastic", "Clear plastic bottle": "plastic",
    "Plastic bottle cap": "plastic", "Disposable plastic cup": "plastic",
    "Other plastic cup": "plastic", "Foam cup": "plastic", "Plastic lid": "plastic",
    "Spread tub": "plastic", "Tupperware": "plastic", "Disposable food container": "plastic",
    "Foam food container": "plastic", "Other plastic container": "plastic",
    "Plastic film": "plastic", "Single-use carrier bag": "plastic",
    "Polypropylene bag": "plastic", "Six pack rings": "plastic",
    "Styrofoam piece": "plastic", "Other plastic": "plastic",
    # 金屬類
    "Aluminium foil": "metal", "Metal bottle cap": "metal", "Food Can": "metal",
    "Aerosol": "metal", "Drink can": "metal", "Metal lid": "metal", "Pop tab": "metal",
    "Scrap metal": "metal",
    # 玻璃類（只收玻璃容器）
    "Glass bottle": "glass", "Glass jar": "glass",
    # 一般垃圾（衛生紙、複合材質包裝、吸管、菸蒂、破玻璃等）
    "Aluminium blister pack": "general", "Carded blister pack": "general",
    "Tissues": "general", "Plastified paper bag": "general", "Garbage bag": "general",
    "Other plastic wrapper": "general", "Crisp packet": "general",
    "Plastic glooves": "general", "Plastic utensils": "general", "Rope & strings": "general",
    "Shoe": "general", "Squeezable tube": "general", "Plastic straw": "general",
    "Paper straw": "general", "Cigarette": "general", "Glass cup": "general",
    "Broken glass": "general",
    # 廚餘
    "Food waste": "food_waste",
    # 略過："Battery"（乾電池另行回收）、"Unlabeled litter"（類別不明）
}

# ---------------------------------------------------------------- ZeroWaste（回收廠輸送帶）
ZEROWASTE_MAP = {"cardboard": "paper", "soft_plastic": "plastic",
                 "rigid_plastic": "plastic", "metal": "metal"}

# ---------------------------------------------------------------- 自己標註的資料
# 標註時直接用英文代號或中文名稱即可
SAME_MAP = {**{c: c for c in CLASSES}, **{zh: c for c, zh in CLASS_ZH.items()}}

PRESETS = {"taco": TACO_MAP, "zerowaste": ZEROWASTE_MAP, "same": SAME_MAP}

DATASET_DIR = os.path.join(ROOT, "datasets", "trash_tw")


# ---------------------------------------------------------------- YOLO 分割格式輸出
def coco_polygon_to_yolo(segmentation, width, height):
    """COCO polygon（可能多段）→ 面積最大的一段，正規化到 [0,1]。不合法回傳 None。"""
    if not isinstance(segmentation, list) or not segmentation:
        return None                                   # RLE 等格式不處理
    best, best_area = None, 0.0
    for seg in segmentation:
        pts = np.asarray(seg, float).reshape(-1, 2)
        if len(pts) < 3:
            continue
        x, y = pts[:, 0], pts[:, 1]
        area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
        if area > best_area:
            best, best_area = pts, area
    if best is None or best_area < 16:
        return None
    best = best / (width, height)
    return np.clip(best, 0, 1)


def yolo_line(cls_idx, poly):
    return f"{cls_idx} " + " ".join(f"{v:.5f}" for v in poly.ravel())


def write_data_yaml(out_dir=DATASET_DIR):
    with open(os.path.join(out_dir, "data.yaml"), "w", encoding="utf-8") as fh:
        fh.write(f"path: {out_dir}\ntrain: images/train\nval: images/val\n")
        fh.write("names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))


def split_of(key, val_ratio=0.15):
    """以檔名決定 train/val，重跑結果一致。"""
    import zlib
    return "val" if (zlib.crc32(str(key).encode()) % 1000) < val_ratio * 1000 else "train"
