"""
存動態校準的參考照片（RGB-D）：標定剛做好、相機／墊子／手臂都在對的位置時跑一次
=====================================================================================
之後分揀時每次拍照都和這張比（vision/dynamic_calib.py）：相機、墊子、手臂被碰動就自動修正，
動太多才停下來要重新標定。手臂要在停靠點（和分揀時量手臂的姿勢一樣）。

  .venv\\Scripts\\python.exe scripts\\calibration\\handeye\\dynamic_ref.py            # 手臂已經在停靠點（只開相機）
  .venv\\Scripts\\python.exe scripts\\calibration\\handeye\\dynamic_ref.py --park     # 先讓手臂回停靠點（手臂會動）
  .venv\\Scripts\\python.exe scripts\\calibration\\handeye\\dynamic_ref.py --check    # 不存：和現在的參考比一次，印出誰動了

重新標定（self_calib.py）寫入後會自動重存；重算範圍（arm_check.py regions --write）之後要再跑一次。
"""
import argparse
import time

from eco_robot.vision import dynamic_calib as dc
from eco_robot.vision import handeye


def main(a):
    cfg = handeye.load_config()
    if not a.check:
        dc.capture_reference(cfg, park=a.park)
        return
    ref = dc.load_reference(cfg)
    if ref is None:
        raise SystemExit("還沒有參考照片")
    if a.park:
        from eco_robot.arm.wlkata import WlkataArm
        arm = WlkataArm(cfg)
        try:
            arm.park()
        finally:
            arm.close()
    src = handeye.open_source(None, cfg)
    try:
        time.sleep(0.5)
        color, depth = src.read_avg(5)
        intr = src.intr
    finally:
        src.stop()
    for w in ("mat", "arm"):
        m = dc.measure(ref, color, depth, intr, w, dc.settings(cfg))
        name = "墊子" if w == "mat" else "手臂"
        print(f"{name}：" + (m["error"] if "error" in m else f"{m['mm']:.2f} mm、{m['deg']:.3f}°（{m['n']} 點）"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--park", action="store_true", help="先讓手臂回停靠點（手臂會動）")
    ap.add_argument("--check", action="store_true", help="不存，只和現在的參考比")
    main(ap.parse_args())
