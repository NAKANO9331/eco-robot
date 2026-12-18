"""
產生貼在積木上的回收物照片（正方形）＋列印用的 A4 頁面
==========================================================
照片取自 TACO 資料集的實拍垃圾（datasets/trash_tw，CC BY 4.0，http://tacodataset.org），
依標註框裁成以物體為中心的正方形。

輸出（預設 block_pictures/）：
  <類別>/<物品名>.png        每張 1000×1000 的正方形照片，也可直接當參考圖：
                              python -m eco_robot.vision.blocks --import assets/block_pictures
  print_<邊長>mm.pdf / .png  A4 列印頁（300 dpi），每張照片印成積木頂面大小，下方註明類別和物品名

    python -m eco_robot.vision.pictures                    # 20、25、30 mm 各出一頁
    python -m eco_robot.vision.pictures --size 22          # 量好積木頂面邊長（mm）只出那一種

列印時選「實際大小／100%」，不要「符合頁面」，印出來量一下格子邊長是否正確。
"""
import argparse
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from eco_robot.paths import DATASETS, ROOT

DATA = os.path.join(DATASETS, "trash_tw")
NAMES = ["paper", "paper_container", "plastic", "metal", "glass", "general", "food_waste"]
ZH = {"paper": "紙類", "paper_container": "紙容器", "plastic": "塑膠類", "metal": "金屬類", "glass": "玻璃類",
      "general": "一般垃圾", "food_waste": "廚餘"}

# (類別, 物品名, TACO 影像) — 挑物體清楚、彼此顏色樣子不同的照片
PICKS = [
    ("plastic", "寶特瓶", "taco_u_00535.jpg"),
    ("plastic", "塑膠罐", "taco_u_00519.jpg"),
    ("metal", "鋁罐", "taco_o_00489.jpg"),
    ("metal", "鐵罐", "taco_o_00021.jpg"),
    ("glass", "玻璃瓶", "taco_o_00793.jpg"),
    ("glass", "啤酒瓶", "taco_u_02618.jpg"),
    ("paper", "紙箱", "taco_o_01165.jpg"),
    ("paper", "廢紙", "taco_o_00850.jpg"),
    ("paper_container", "紙杯", "taco_u_00317.jpg"),
    ("paper_container", "鋁箔包", "taco_o_01498.jpg"),
    ("general", "衛生紙", "taco_u_03592.jpg"),
    ("general", "零食包裝", "taco_u_03535.jpg"),
    ("food_waste", "蘋果核", "taco_o_00092.jpg"),
]
CREDIT = "Photos: TACO dataset (tacodataset.org), CC BY 4.0, cropped"


def find(name):
    for split in ("train", "val"):
        f = os.path.join(DATA, "images", split, name)
        if os.path.exists(f):
            return f, os.path.join(DATA, "labels", split, name[:-4] + ".txt")
    raise SystemExit(f"找不到 {name}（datasets/trash_tw 要先用 prepare_data.py 準備好）")


def square_photo(cls, name, size=1000, margin=0.15):
    """標註裡這個類別最大的物體 → 以它為中心、留一點邊的正方形。"""
    img_f, lab_f = find(name)
    img = cv2.imdecode(np.fromfile(img_f, np.uint8), cv2.IMREAD_COLOR)
    H, W = img.shape[:2]
    boxes = []
    for line in open(lab_f):
        r = line.split()
        if r and NAMES[int(r[0])] == cls:
            p = np.array(r[1:], float).reshape(-1, 2) * (W, H)
            boxes.append((*p.min(0), *p.max(0)))
    x0, y0, x1, y1 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    s = min(max(x1 - x0, y1 - y0) * (1 + 2 * margin), W, H)
    X = int(np.clip((x0 + x1 - s) / 2, 0, W - s))
    Y = int(np.clip((y0 + y1 - s) / 2, 0, H - s))
    crop = img[Y:Y + int(s), X:X + int(s)]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA if s > size else cv2.INTER_CUBIC)


def font(px):
    for f in ("msjh.ttc", "msjhbd.ttc", "mingliu.ttc", "PingFang.ttc", "NotoSansCJK-Regular.ttc"):
        try:
            return ImageFont.truetype(f, px)
        except OSError:
            continue
    return ImageFont.load_default()


def sheet(photos, size_mm, dpi=300):
    """A4 直式，每格＝照片（size_mm 正方形，外框細灰線當裁切線）＋下方文字。"""
    mm = dpi / 25.4
    W, H = int(210 * mm), int(297 * mm)
    page = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(page)
    side = int(round(size_mm * mm))
    gap, label = int(8 * mm), int(9 * mm)
    cols = max(1, (W - 2 * int(12 * mm) + gap) // (side + gap))
    x0, y = int(12 * mm), int(18 * mm)
    d.text((x0, int(8 * mm)), f"積木頂面照片  邊長 {size_mm} mm（列印選實際大小 100%）", fill="black", font=font(int(4 * mm)))
    f_lab = font(int(2.6 * mm))
    for i, (cls, item, img) in enumerate(photos):
        c, r = i % cols, i // cols
        x, yy = x0 + c * (side + gap), y + r * (side + gap + label)
        if yy + side + label > H - int(12 * mm):
            raise SystemExit(f"{size_mm} mm 一頁放不下，請改小一點或減少照片")
        tile = Image.fromarray(cv2.cvtColor(cv2.resize(img, (side, side), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
        page.paste(tile, (x, yy))
        d.rectangle([x - 1, yy - 1, x + side, yy + side], outline=(170, 170, 170), width=1)
        d.text((x, yy + side + int(1.2 * mm)), f"{ZH[cls]}\n{item}", fill="black", font=f_lab, spacing=2)
    d.text((x0, H - int(10 * mm)), CREDIT, fill=(110, 110, 110), font=font(int(2.4 * mm)))
    return page


def main(a):
    os.makedirs(a.out, exist_ok=True)
    photos = []
    for cls, item, name in PICKS:
        img = square_photo(cls, name)
        p = os.path.join(a.out, cls, item + ".png")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        cv2.imencode(".png", img)[1].tofile(p)
        photos.append((cls, item, img))
    with open(os.path.join(a.out, "來源.txt"), "w", encoding="utf-8") as fh:
        fh.write(CREDIT + "\n\n" + "\n".join(f"{ZH[c]}\t{i}\t{n}" for c, i, n in PICKS) + "\n")
    for s in a.size:
        pg = sheet(photos, s)
        base = os.path.join(a.out, f"print_{s:g}mm")
        pg.save(base + ".pdf", resolution=300)
        pg.save(base + ".png", dpi=(300, 300))
        print("列印頁 →", base + ".pdf")
    print(f"{len(photos)} 張正方形照片 → {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", type=float, nargs="+", default=[20, 25, 30], help="積木頂面邊長（mm），可給多個")
    ap.add_argument("--out", default=os.path.join(ROOT, "assets", "block_pictures"))
    main(ap.parse_args())
