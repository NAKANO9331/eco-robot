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
    return handeye.synthetic_frame(CALIB, CFG, sides=True)   # 真的相機看得到側面


def test_calibration_matches_selfcal_points():
    """2026-12-17 傍晚：相機被碰動後重新標定，夾爪輪流轉 90、0、-90、0 放 15 點（out/selfcal_20261217_174841）。
    積木頂面中心（D405 相機座標，彩色遮罩投到頂面、扣掉側面偏差）→ 手臂放下積木的位置。
    積木 = 指令 + R(c)(h + 滑動 × u)，h、u 在夾爪座標；手指有兩個方向，兩個方向都要準：
    不算滑動時的整體誤差（撿取時真正會偏的量）中位數要在 4 mm 內。相機或手臂移動後重新標定，這裡的點要跟著換。"""
    R, t = CALIB
    cam = np.array([[-176.49, 25.97, 436.01], [-41.31, 28.84, 426.13], [-68.09, 104.44, 396.26], [-50.17, 76.99, 406.58], [11.83, 52.01, 413.04], [-14.37, 120.5, 386.09], [30.23, 50.42, 412.52], [41.38, 141.14, 373.89], [78.79, 61.85, 404.63], [102.56, 132.25, 373.68], [97.31, 72.96, 398.79], [92.82, 29.61, 417.2], [238.49, 77.4, 387.87], [219.17, 19.26, 413.42], [278.47, -25.59, 428.35]])
    robot = np.array([[140, -215], [140, -65], [245, -90], [195, -65], [150, -25], [235, -25], [180, 5], [255, 35], [155, 40], [245, 90], [200, 75], [130, 75], [165, 200], [110, 200], [80, 245]], float)
    c = np.radians([90, 0, -90, 0] * 3 + [90, 0, -90])
    Rc = np.stack([np.stack([np.cos(c), -np.sin(c)], -1), np.stack([np.sin(c), np.cos(c)], -1)], 1)
    h, u = np.array(CFG["gripper"]["tcp_offset"]), np.array([-0.595, 0.804])
    e = (cam @ R.T + t)[:, :2] - robot - Rc @ h
    perp = np.abs(np.einsum("ni,ni->n", e, Rc @ np.array([-u[1], u[0]])))
    assert np.median(perp) < 2.0 and perp.max() < 4.5
    assert np.median(np.linalg.norm(e, axis=1)) < 4.0 and np.linalg.norm(e, axis=1).max() < 7.0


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


def test_color_ignores_background_off_table(frame):
    """撿取區外的同色東西（背景雜物、已放進放置區的積木）不算，也不會算進「吸不到」。"""
    color, depth, intr = frame
    c, d = color.copy(), depth.copy()
    c[20:50, 20:50] = handeye.BGR["Red"]
    d[20:50, 20:50] = 0.25                                            # 離相機 25 cm：遠高於撿取區
    c[60:90, 20:50] = handeye.BGR["Green"]
    d[60:90, 20:50] = 1.5                                             # 比桌面還遠（地上、櫃子後面）
    loc = handeye.HandEyeLocator(handeye.ColorDetector(CFG), CALIB, CFG)
    objs = loc.locate(c, d, intr)
    assert len(objs) == len(handeye.SYN_BLOCKS) and all(o["suction"] is not None for o in objs)
    x, y, _ = CFG["drop_zones"]["plastic"]                            # 放好的積木：在桌上，但在撿取區外
    color2, depth2, _ = handeye.synthetic_frame(CALIB, CFG, blocks=[("Red", x, y)], intr=intr)
    assert loc.locate(color2, depth2, intr) == []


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
    gx, gy = next((x, y) for n, x, y in handeye.SYN_BLOCKS if n == "Green")
    assert metal["suction"] is not None and abs(metal["robot_mm"][0] - gx) < 3 and abs(metal["robot_mm"][1] - gy) < 3
    assert flat["suction"] is None and not flat["depth_ok"]           # 只有桌面：沒有高出桌面的點
    assert glass["suction"] is None and "沒有深度" in glass["note"]


def test_drop_zones_outside_pick_area():
    """放進放置格的積木不能又被當成要撿的；模擬積木都要在撿取區裡。"""
    a = CFG["pick_area"]
    for cls, (x, y, z) in CFG["drop_zones"].items():
        assert not handeye.in_area(a, x, y), cls
    for cls, cells in CFG.get("drop_cells", {}).items():
        assert cls in CFG["drop_zones"] and all(not handeye.in_area(a, x, y) for x, y in cells), cls
    for _, x, y in handeye.SYN_BLOCKS:
        assert handeye.in_area(a, x, y), (x, y)


def test_pick_area_polygon_excludes_grids_and_far_points():
    a = {"polygon": [[0, -200], [400, -200], [400, 200], [0, 200]], "exclude": [[[100, -150], [200, -150], [200, -50], [100, -50]]],
         "reach": [0, 265], "x": [135, 400], "z": [65, 140]}
    assert handeye.in_area(a, 200, 0, 85)
    assert not handeye.in_area(a, 150, -100, 85)          # 格子裡（放置區）
    assert not handeye.in_area(a, 300, 0, 85)             # 太遠
    assert not handeye.in_area(a, 130, 0, 85)             # 太靠近底座（x < 135）
    assert not handeye.in_area(a, 200, 0, 150)            # 太高
    assert not handeye.in_area(a, 200, 250, 85)           # 墊子外


PUMP = dict(CFG, effector="pump", z_floor=None, min_x=None, z_table=42.8, park=[140.0, 130.0, 180.0], retract=None)


def test_pick_sequence_same_as_hand_eye():
    """吸盤：和 Hand-eye 專案一樣的取放順序。"""
    arm = WlkataArm(PUMP, dry_run=True, dry_sleep=0, verbose=False)
    arm.pick_and_place((160.0, -30.0, 62.8), (150.0, 90.0, 64.8))
    assert arm.log == ["move motion=0 x=160.0 y=-30.0 z=140.0", "move motion=1 x=160.0 y=-30.0 z=61.8", "pump 1",
                       "move motion=1 x=160.0 y=-30.0 z=140.0", "move motion=0 x=150.0 y=90.0 z=140.0",
                       "move motion=1 x=150.0 y=90.0 z=64.8", "pump 2", "pump 0", "move motion=1 x=150.0 y=90.0 z=140.0",
                       "move motion=0 x=140.0 y=130.0 z=180.0"]


def park_moves(cfg):
    """park()：先在 transit_z 到待機點上方，待機點比較低時再直線往下。"""
    x, y, z = cfg["park"][:3]
    tz = cfg["transit_z"]
    out = ["move motion=0 x={:.1f} y={:.1f} z={:.1f}".format(x, y, max(tz, z))]
    return out + (["move motion=1 x={:.1f} y={:.1f} z={:.1f}".format(x, y, z)] if z < tz else [])


def test_gripper_pick_sequence():
    """舵機夾爪：上方張開 → 轉到和積木的邊平行 → 指尖下到離桌 grip_h → 夾緊 → 抬起 → 放置點貼桌張開。不送氣泵指令。"""
    cfg = dict(CFG, effector="gripper", z_table=65.0, z_floor=70.0,
               gripper=dict(CFG["gripper"], tcp_offset=[0.0, 0.0], yaw0=0.0, grip_seq=None, release_seq=None), drop_yaw=None, retract=None)   # 偏移、放下對齊、縮回另外測
    g = cfg["gripper"]
    arm = WlkataArm(cfg, dry_run=True, dry_sleep=0, verbose=False)
    arm.pick_and_place((200.0, 10.0, 85.0), (172.0, -150.0, 64.8), yaw=80.0)   # 積木轉 80° = 轉 -10° 就對齊
    zg, zd, c = 65.0 + g["grip_h"], 65.0 + g["grip_h"] + g["drop_lift"], cfg["orientation"]["c"] - 10.0 * g["c_sign"]
    assert arm.log == [f"move motion=0 x=200.0 y=10.0 z=140.0 c={c}", f"gripper S{g['open_s']}",
                       f"move motion=1 x=200.0 y=10.0 z={zg} c={c}", f"gripper S{g['close_s']}",
                       f"move motion=1 x=200.0 y=10.0 z=140.0 c={c}", "move motion=0 x=172.0 y=-150.0 z=140.0",
                       f"move motion=1 x=172.0 y=-150.0 z={zd}", f"gripper S{g['open_s']}",
                       "move motion=1 x=172.0 y=-150.0 z=140.0"] + park_moves(cfg)


def test_gripper_refuses_pump_and_unsafe_moves():
    """夾爪和氣泵同一條訊號，pump(1) 會送 S1000：直接拒絕。z 低於 z_floor（指尖碰桌）、x 小於 min_x（撞相機）也拒絕。"""
    cfg = dict(CFG, effector="gripper", z_floor=70.0, min_x=120.0, reach_max=282.0)
    arm = WlkataArm(cfg, dry_run=True, dry_sleep=0, verbose=False)
    for bad in (lambda: arm.pump(1), lambda: arm.move_to(200.0, 0.0, 69.0), lambda: arm.move_to(100.0, 0.0, 140.0),
                lambda: arm.move_to(290.0, 0.0, 140.0)):                       # 離底座太遠（reach_max）
        with pytest.raises(RuntimeError):
            bad()
    assert arm.log == []


@pytest.mark.parametrize("yaw, turn", [(0.0, 0.0), (30.0, 30.0), (60.0, -30.0), (89.0, -1.0), (45.0, -45.0)])
def test_gripper_turns_least(yaw, turn):
    """正方形積木每 90° 一樣：夾爪只轉 ±45° 以內。"""
    cfg = dict(CFG, effector="gripper", gripper=dict(CFG["gripper"], yaw0=0.0))
    arm = WlkataArm(cfg, dry_run=True, dry_sleep=0, verbose=False)
    assert arm.grasp_c(yaw) == pytest.approx(cfg["orientation"]["c"] + cfg["gripper"]["c_sign"] * turn)


def test_gripper_compensates_tcp_offset():
    """指尖中心離轉軸 (0, -10) mm：c 不轉時指令往 +y 補 10；積木要夾爪轉 +90°（逆時針）時偏移轉到 (+10, 0)，指令往 -x 補。
    yaw0：積木的邊和指尖平行時相機量到的 yaw。"""
    cfg = dict(CFG, effector="gripper", gripper=dict(CFG["gripper"], tcp_offset=[0.0, -10.0], yaw0=30.0, c_sign=1.0))
    arm = WlkataArm(cfg, dry_run=True, dry_sleep=0, verbose=False)
    c0 = cfg["orientation"]["c"]
    assert arm.tool_xy(200.0, 0.0) == pytest.approx((200.0, 10.0))
    assert arm.tool_xy(200.0, 0.0, c0 + 90.0) == pytest.approx((190.0, 0.0))
    assert arm.grasp_c(30.0) == pytest.approx(c0) and arm.grasp_c(50.0) == pytest.approx(c0 + 20.0)
    pump = WlkataArm(dict(cfg, effector="pump"), dry_run=True, dry_sleep=0, verbose=False)
    assert pump.tool_xy(200.0, 0.0, 90.0) == (200.0, 0.0)


def test_gripper_aligns_block_with_grid_at_drop():
    """放下前夾爪轉到讓積木的邊和格線平行：yaw0 = 34（c = 0 時夾著的積木是 34°），格線 17.6° → 放下時 c = -16.4。
    指尖偏移也要用放下時的 c 補。"""
    cfg = dict(CFG, effector="gripper", z_table=65.0, z_floor=70.0, drop_yaw=17.6,
               gripper=dict(CFG["gripper"], tcp_offset=[0.0, -10.0], yaw0=34.0, c_sign=1.0), orientation=dict(CFG["orientation"], c=0))
    arm = WlkataArm(cfg, dry_run=True, dry_sleep=0, verbose=False)
    arm.pick_and_place((200.0, 10.0, 85.0), (172.0, -150.0, 64.8), yaw=34.0)
    dx, dy = arm.tool_xy(172.0, -150.0, -16.4)
    drops = [m for m in arm.log if m.startswith("move") and f"x={round(dx, 1)}" in m]
    assert len(drops) == 3 and all(m.endswith("c=-16.4") for m in drops), arm.log
    assert (round(dx, 1), round(dy, 1)) != (172.0, -150.0)


def test_moves_retract_before_extending():
    """換點一律先直線縮回 retract 再直線伸出（2026-12-16：伸長時直接轉差點打到三腳架）。
    沒有關節移動；每兩個不同位置之間，一定有一端是縮回點，或是同一點上下（夾、放、待機點下降）。"""
    hub = (150.0, 0.0)
    cfg = dict(CFG, effector="gripper", z_table=65.0, z_floor=70.0, retract=list(hub), min_x=100.0, park=[120.0, -250.0, 110.0])
    arm = WlkataArm(cfg, dry_run=True, dry_sleep=0, verbose=False)
    arm.park()
    arm.pick_and_place((240.0, 100.0, 85.0), (169.3, -129.4, 65.0), yaw=20.0)
    moves = [m for m in arm.log if m.startswith("move")]
    assert moves and all("motion=1" in m for m in moves), moves
    xy = [tuple(float(w.split("=")[1]) for w in m.split()[2:4]) for m in moves]
    for a, b in zip(xy, xy[1:]):
        assert a == b or a == hub or b == hub, (a, b, moves)
    assert hub in xy[:2]                                   # 位置不明時（剛開機）先回縮回點


def test_stop_interrupts_and_cancels():
    stop = threading.Event()

    class Stopped(Exception):
        pass

    def checkpoint():
        if stop.is_set():
            raise Stopped()
    arm = WlkataArm(PUMP, dry_run=True, dry_sleep=0.1, checkpoint=checkpoint, verbose=False)
    threading.Timer(0.25, stop.set).start()
    t0 = time.time()
    with pytest.raises(Stopped):
        arm.pick_and_place((160.0, -30.0, 62.8), (150.0, 90.0, 64.8))
    arm.cancel()
    assert time.time() - t0 < 1.0 and "pump 2" not in arm.log and arm.log[-1] == "cancel" and arm.pos is None


def test_touching_blocks_of_different_colors_stay_separate():
    """兩塊不同色的積木靠在一起：高出桌面的區域連成一塊，也要各自認成一塊 25 mm 的積木（2026-12-17 實機放置格）。"""
    x, y = handeye.SYN_BLOCKS[1][1:]
    color, depth, intr = handeye.synthetic_frame(CALIB, CFG, [("Red", x, y), ("Green", x + 26.0, y)], sides=True)
    loc = handeye.HandEyeLocator(handeye.ColorDetector(CFG), CALIB, CFG)
    objs = loc.locate(color, depth, intr) + loc.outside
    got = {o["raw"]: o["robot_mm"][:2] for o in objs if o.get("robot_mm")}
    assert set(got) == {"Red", "Green"}, [r["note"] for r in loc.rejected]
    assert np.hypot(got["Red"][0] - x, got["Red"][1] - y) < 4.0
    assert np.hypot(got["Green"][0] - x - 26.0, got["Green"][1] - y) < 4.0


def test_gripper_grips_in_steps_and_reseats():
    """夾法：分段合上、夾緊後鬆一點再夾緊；放開也分段張開。"""
    cfg = dict(CFG, effector="gripper", gripper=dict(CFG["gripper"], grip_seq=[35, 45, 55, 47, 55], release_seq=[48, 30, 20]))
    arm = WlkataArm(cfg, dry_run=True, dry_sleep=0, verbose=False)
    arm.grip(); arm.release()
    assert [m for m in arm.log if m.startswith("gripper")] == [f"gripper S{v}" for v in (35, 45, 55, 47, 55, 48, 30, 20)]


def test_block_height_check_allows_low_reading_not_high():
    """黃色積木深度量起來偏低（實拍 11～13.5 mm）：偏低容許到 10 mm；偏高仍只容許 7 mm（底座、線材）。"""
    loc = handeye.HandEyeLocator(handeye.ColorDetector(CFG), CALIB, CFG)
    H = np.zeros((120, 120))
    mask = np.zeros((120, 120), bool)
    mask[50:70, 50:70] = True
    g = np.mgrid[0:25:2.0, 0:25:2.0].reshape(2, -1).T
    top = np.c_[g, np.zeros(len(g))]
    assert loc.not_block(mask, top, 12.5, H) == ""
    assert "高度" in loc.not_block(mask, top, 9.0, H)
    assert "高度" in loc.not_block(mask, top, 28.0, H)
