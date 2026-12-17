"""挑下一個要撿的物體（arm/sort_trash.py 與 arm/server.py 共用，不依賴相機與 OpenCV）。"""
import math

from eco_robot.arm.mirobot import reachable

M2CM = 100.0


def pick_target(objs, failed, min_conf, press_cm, pick, verbose=True):
    """依信心排序，挑第一個：要撿的類別、有分類桶、有吸取點、手臂到得了、沒失敗過的物體。
    回傳 (物體, (x, y, z) cm)；沒有就回傳 (None, None)。"""
    for o in sorted(objs, key=lambda o: -o["conf"]):
        sp = o.get("suction")
        if o["cls"] not in pick or o["conf"] < min_conf or sp is None or o["bin"] is None:
            continue
        x, y, z = sp["x"] * M2CM, sp["y"] * M2CM, sp["z"] * M2CM - press_cm
        if any(math.dist((x, y), f) < 2.0 for f in failed):
            continue
        if not reachable(x, y, z):
            if verbose:
                print(f"  略過 {o['zh']}：({x:.1f}, {y:.1f}, {z:.1f}) cm 手臂到不了")
            continue
        return o, (x, y, z)
    return None, None
