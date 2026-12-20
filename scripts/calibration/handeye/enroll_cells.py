"""
用放置格當標準答案，幫圖片積木補參考圖（只開相機，手臂不動）
=================================================================
把每塊積木放進「它那類」的放置格（塑膠放塑膠格、玻璃放玻璃格…），跑一次：每格裡看到的積木頂面
就存成那一類的參考圖（config/block_refs/<類別>/<物品名>_cell_<時間>.png）。換個角度、換一格再跑，
多存幾個方向和位置，認圖就比較不怕光線和角度（2026-12-20 實機：每類只有 1～2 張相機拍的參考圖，寶特瓶認成紙）。
物品名用那一類資料夾裡原圖（*_src.png）的名字。

  .venv\\Scripts\\python.exe scripts\\calibration\\handeye\\enroll_cells.py           # 看一次、印出每格認成什麼，不存
  .venv\\Scripts\\python.exe scripts\\calibration\\handeye\\enroll_cells.py --save    # 存
"""
import argparse
import math
import os
import time
from pathlib import Path

from eco_robot.paths import ROOT
from eco_robot.vision import handeye
from eco_robot.vision.blocks import _imwrite


def item_name(refs, cls):
    src = sorted((refs / cls).glob("*_src.*")) or sorted((refs / cls).glob("*.*"))
    return src[0].stem.split("_")[0] if src else cls


def main(a):
    cfg = handeye.load_config()
    refs = Path(cfg.get("block", {}).get("refs", "config/block_refs"))
    refs = refs if refs.is_absolute() else ROOT / refs
    src = handeye.open_source(None, cfg)
    try:
        color, depth = src.read_avg(5)
        intr = src.intr
    finally:
        src.stop()
    det = handeye.make_detector("block", cfg=cfg)
    loc = handeye.HandEyeLocator(det, handeye.load_calib(cfg["calib"]), cfg)
    loc.locate(color, depth, intr)
    faces = [f for f in det.last if f["face"] is not None]
    stamp, n = time.strftime("%Y%m%d_%H%M%S"), 0
    for cls, cells in cfg.get("drop_cells", {}).items():
        name = item_name(refs, cls)
        for x, y in cells:
            near = [f for f in faces if math.dist(f["rect_mm"][0], (x, y)) < a.radius]
            if not near:
                continue
            f = min(near, key=lambda f: math.dist(f["rect_mm"][0], (x, y)))
            ok = "✓" if f["cls"] == cls else "✗"
            print(f"  {cls:16s} 格 ({x:.0f}, {y:.0f})：{name}，現在認成 {f['item']} {f['conf']:.2f} {ok}")
            if a.save:
                p = os.path.join(refs, cls, f"{name}_cell_{stamp}_{n}.png")
                _imwrite(p, f["face"])
                n += 1
    print(f"存了 {n} 張參考圖" if a.save else "（加 --save 才會存）")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--radius", type=float, default=15.0, help="積木中心離格子中心幾 mm 內算在格子裡")
    main(ap.parse_args())
