"""Hand-eye 相機偵測與 WLKATA 驅動（不需相機、手臂）：用手眼標定反推的假畫面測座標，用乾跑測取放順序與停止。
執行：.venv\\Scripts\\python.exe -m pytest"""
import threading
import time

import numpy as np
import pytest

from eco_robot.arm.wlkata import WlkataArm  # noqa: E402
from eco_robot.vision import handeye  # noqa: E402

CFG = handeye.load_config()
CALIB = handeye.load_calib(CFG["calib"])


@pytest.fixture(scope="module")
def frame():
    return handeye.synthetic_frame(CALIB, CFG)


def test_calibration_matches_hand_eye_points():
    """Hand-eye/solve_calib.py 的 4 個底圖點：標定檔轉出來的誤差應在幾 mm 內。"""
    R, t = CALIB
    cam = np.array([[53.50, 92.99, 425.10], [-55.21, -49.56, 510.70], [-11.58, -73.33, 532.40], [96.30, 69.78, 442.60]])
    robot = np.array([[150, -100, 42.8], [150, 100, 42.8], [200, 100, 42.8], [200, -100, 42.8]])
    assert np.abs(cam @ R.T + t - robot).max() < 10


def test_color_blocks_located(frame):
    color, depth, intr = frame
    loc = handeye.HandEyeLocator(handeye.ColorDetector(CFG), CALIB, CFG)
    objs = loc.locate(color, depth, intr)
    assert len(objs) == len(handeye.SYN_BLOCKS)
    for name, bx, by in handeye.SYN_BLOCKS:
        o = min(objs, key=lambda o: np.hypot(o["robot_mm"][0] - bx, o["robot_mm"][1] - by))
        assert o["raw"] == name and o["cls"] == CFG["color_classes"][name]
        assert np.hypot(o["robot_mm"][0] - bx, o["robot_mm"][1] - by) < 2.0
        assert abs(o["robot_mm"][2] - (CFG["z_table"] + 20)) < 0.5 and o["suction"] is not None


class MaskDetector:
    """假的分類模型：在指定像素範圍給一個遮罩（測 yolo 這條路，不需權重）。"""

    def __init__(self, dets):
        self.dets = dets

    def predict(self, bgr):
        from eco_robot.vision.model_zoo import Det
        out = []
        for cls, (x1, y1, x2, y2) in self.dets:
            m = np.zeros(bgr.shape[:2], bool)
            m[y1:y2, x1:x2] = True
            out.append(Det(cls=cls, conf=0.8, box=np.array([x1, y1, x2, y2], float), mask=m, source="fake"))
        return out


def test_yolo_path_and_flat_or_missing_depth(frame):
    color, depth, intr = frame
    d = depth.copy()
    blob = np.argwhere((color == handeye.BGR["Green"]).all(-1))       # 綠色積木的像素範圍
    (y1, x1), (y2, x2) = blob.min(0), blob.max(0) + 1
    d[0:20, 0:20] = 0                                                 # 角落沒有深度
    det = MaskDetector([("metal", (x1, y1, x2, y2)), ("plastic", (300, 400, 330, 430)), ("glass", (0, 0, 20, 20))])
    objs = handeye.HandEyeLocator(det, CALIB, CFG).locate(color, d, intr)
    metal, flat, glass = objs
    assert metal["suction"] is not None and abs(metal["robot_mm"][0] - 190) < 3 and abs(metal["robot_mm"][1] - 10) < 3
    assert flat["suction"] is None and not flat["depth_ok"]           # 只有桌面：沒有高出桌面的點
    assert glass["suction"] is None and "沒有深度" in glass["note"]


def test_drop_zones_outside_pick_area():
    a = CFG["pick_area"]
    for cls, (x, y, z) in CFG["drop_zones"].items():
        assert not (a["x"][0] <= x <= a["x"][1] and a["y"][0] <= y <= a["y"][1]), cls


def test_pick_sequence_same_as_hand_eye():
    arm = WlkataArm(CFG, dry_run=True, dry_sleep=0, verbose=False)
    arm.pick_and_place((160.0, -30.0, 62.8), (150.0, 90.0, 64.8))
    assert arm.log == ["move motion=0 x=160.0 y=-30.0 z=140.0", "move motion=1 x=160.0 y=-30.0 z=61.8", "pump 1",
                       "move motion=1 x=160.0 y=-30.0 z=140.0", "move motion=0 x=150.0 y=90.0 z=140.0",
                       "move motion=1 x=150.0 y=90.0 z=64.8", "pump 2", "pump 0", "move motion=1 x=150.0 y=90.0 z=140.0",
                       "move motion=0 x=140.0 y=130.0 z=180.0"]


def test_stop_interrupts_and_cancels():
    stop = threading.Event()

    class Stopped(Exception):
        pass

    def checkpoint():
        if stop.is_set():
            raise Stopped()
    arm = WlkataArm(CFG, dry_run=True, dry_sleep=0.1, checkpoint=checkpoint, verbose=False)
    threading.Timer(0.25, stop.set).start()
    t0 = time.time()
    with pytest.raises(Stopped):
        arm.pick_and_place((160.0, -30.0, 62.8), (150.0, 90.0, 64.8))
    arm.cancel()
    assert time.time() - t0 < 1.0 and "pump 2" not in arm.log and arm.log[-1] == "cancel" and arm.pos is None
