"""不靠座標紙的辨識與標定（不需相機、手臂）：桌面平面、顏色積木的形狀檢查、手臂自己放積木的標定流程。
執行：.venv\\Scripts\\python.exe -m pytest"""
import numpy as np
import pytest

from eco_robot.vision import handeye, selfcal, table

# 撿取區另外固定：模擬的積木擺在 (150～240, -110～110)、桌面 42.8，不跟實機設定檔的撿取區走
CFG = dict(handeye.load_config(), pick_area={"x": [120, 280], "y": [-150, 150], "z": [40, 140]})
CALIB = (np.array([[0.8357402525104559, -0.41890037575858197, 0.3550502859076146],     # 固定的測試用相機姿勢
                   [-0.5446412302038387, -0.7147967792764985, 0.4386701433856577],
                   [0.07002971294963997, -0.5599893209028752, -0.8255348567922058]]),
         np.array([-7.7747844219776425, -191.1235364761368, 441.287803001051]))
I1280 = handeye.Intrinsics(1280, 720, 645.0, 645.0, 640.0, 360.0)
# 實機 2026-12-15：相機在工作區正上方（手臂對面），離桌約 400 mm、傾斜約 12°。手臂自己標定的流程用這個姿勢模擬。
CALIB_TOP = (np.array([[-0.37647382205201846, 0.921690912570196, -0.0935591951390397],
                       [0.9136032200886111, 0.35261928628084055, -0.20245689710778395],
                       [-0.15361190563646554, -0.161695703802885, -0.9748117160859441]]),
             np.array([272.6, 99.9, 42.8 + 403.2]))


def compose(*frames):
    """幾張假畫面疊起來：每個像素取最近的那張（深度最小）。"""
    colors = np.stack([f[0] for f in frames])
    depths = np.stack([f[1] for f in frames])
    k = depths.argmin(0)
    return np.take_along_axis(colors, k[None, ..., None], 0)[0], np.take_along_axis(depths, k[None], 0)[0]


def test_plane_fit_tilted():
    rng = np.random.default_rng(1)
    xy = rng.uniform(-200, 200, (3000, 2))
    z = 40 + 0.03 * xy[:, 0] - 0.02 * xy[:, 1] + rng.normal(0, 0.8, 3000)
    pts = np.c_[xy, z]
    pts[:300, 2] += 25                                            # 桌上的東西
    n, d = table.fit_plane(pts, up=(0, 0, 1))
    assert np.abs(table.height((n, d), pts[300:])).max() < 4 and np.median(table.height((n, d), pts[:300])) > 20


def test_color_rejects_light_on_arm_base():
    """綠色電源燈（16 mm、在高出桌面的手臂底座上）不算積木；旁邊真的積木照常認得。"""
    cfg = dict(CFG, z_table=42.8)
    blocks = handeye.synthetic_frame(CALIB, cfg, [("Green", 200.0, 0.0), ("Red", 170.0, -40.0)], intr=I1280, sides=True)
    base = handeye.synthetic_frame(CALIB, cfg, [((90, 90, 90), 150.0, 60.0, 20.0)], size_mm=80.0, intr=I1280)
    led = handeye.synthetic_frame(CALIB, cfg, [("Green", 150.0, 60.0, 40.0)], size_mm=16.0, intr=I1280)
    color, depth = compose(blocks[:2], base[:2], led[:2])
    loc = handeye.HandEyeLocator(handeye.ColorDetector(cfg), CALIB, cfg)
    objs = loc.locate(color, depth, I1280)
    assert sorted(o["raw"] for o in objs) == ["Green", "Red"]
    assert all(o["suction"] for o in objs) and len(loc.rejected) >= 1
    g = next(o for o in objs if o["raw"] == "Green")
    assert np.hypot(g["robot_mm"][0] - 200, g["robot_mm"][1]) < 2.5


def test_white_top_block_located_at_center():
    """只有側面有顏色、頂面是白色的積木：位置要是整塊的中心，不能偏向看得到的側面。"""
    cfg = dict(CFG, z_table=42.8)
    white = handeye.synthetic_frame(CALIB, cfg, [((235, 235, 235), 200.0, 0.0)], intr=I1280)
    side = handeye.synthetic_frame(CALIB, cfg, [("Red", 200.0, 0.0, -6.0)], size_mm=33.0, intr=I1280)  # 稍大稍低＝露出的紅色側緣
    color, depth = compose(white[:2], side[:2])
    objs = handeye.HandEyeLocator(handeye.ColorDetector(cfg), CALIB, cfg).locate(color, depth, I1280)
    assert len(objs) == 1 and objs[0]["raw"] == "Red"
    assert np.hypot(objs[0]["robot_mm"][0] - 200, objs[0]["robot_mm"][1]) < 2.5 and objs[0]["robot_mm"][2] == 62.8


def test_solve_recovers_camera_pose():
    R, t = CALIB
    zt = 42.8
    arm = np.array([[x, y, zt + 20] for x in (160, 200, 240) for y in (-110, 0, 110)], float)
    cam = (arm - t) @ R                                           # 手臂 → 相機
    tab = np.array([[0, 0, zt], [100, 0, zt], [0, 100, zt]], float)
    tc = (tab - t) @ R
    n = np.cross(tc[1] - tc[0], tc[2] - tc[0])
    n /= np.linalg.norm(n)
    n = n if -n @ tc[0] > 0 else -n
    res = selfcal.solve((n, -n @ tc[0]), cam, arm[:, :2], zt)
    assert np.abs(res["R"] - R).max() < 1e-6 and np.abs(res["t"] - t).max() < 1e-4


def rotz(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def z_pick(cfg):
    """設定檔 → 最低會下到的手臂 z（夾爪：指尖離桌 grip_h；吸盤：頂面再壓 1 mm）。"""
    if cfg.get("effector") == "gripper":
        return cfg["z_table"] + cfg["gripper"]["grip_h"]
    return cfg["z_table"] + 20.0 - 1.0


class FakeArm:
    """假手臂：吸盤真正的位置 = 指令位置 + err（模擬底座不在原點、工具偏移）。會吸住、放下積木。
    積木吸在吸盤上可以偏一點（rel，跟著工具轉角 c 一起轉），像實機人工對準不準的情況。"""

    def __init__(self, err, zt, bh=20.0, cfg=None):
        self.err, self.zt, self.bh = np.array(err, float), zt, bh
        g = (cfg or CFG).get("effector") == "gripper"
        self.grab_h = (cfg or CFG)["gripper"]["grip_h"] if g else bh   # 拿著時：工具尖端離積木底部多高
        self.grab_ok = bh - 5.0 if g else bh + 0.5                      # 工具尖端低於這個（離桌面）才拿得起來
        self.cmd, self.held, self.block, self.log = (140.0, 130.0, 180.0), False, None, []
        self.c, self.rel = 0.0, np.zeros(2)

    def tcp(self):
        return np.array(self.cmd) + self.err

    def held_xy(self):
        return self.tcp()[:2] + rotz(self.c) @ self.rel

    def home(self):
        self.log.append("home")

    def park(self):
        self.move_to(140.0, 130.0, 180.0)

    def move_to(self, x, y, z, motion=0, c=None):
        self.cmd, self.c = (x, y, z), (0.0 if c is None else c)
        self.zs = getattr(self, "zs", []) + [z]

    def hold(self, s):
        pass

    def grip(self):
        self.log.append("grip")
        p = self.tcp()
        if self.block is not None and np.hypot(*(p[:2] - self.block)) < 8 and p[2] <= self.zt + self.grab_ok:
            self.held, self.rel, self.block = True, rotz(-self.c) @ (self.block - p[:2]), None

    def release(self):
        self.log.append("release")
        if self.held:
            self.held, self.block = False, self.held_xy()

    def open(self):
        self.log.append("open")

    def ee_off(self):
        self.release()
        self.log[-1] = "ee_off"


class FakeCam:
    def __init__(self, arm, cfg):
        self.arm, self.cfg, self.intr = arm, cfg, I1280

    def read_avg(self, n=1):
        a, zt, bh = self.arm, self.cfg["z_table"], self.cfg["block_height_mm"]
        if a.held:
            p, xy = a.tcp(), a.held_xy()
            blocks = [("Red", xy[0], xy[1], p[2] - a.grab_h - zt)]
        else:
            blocks = [] if a.block is None else [("Red", *a.block)]
        color, depth, _ = handeye.synthetic_frame(CALIB_TOP, self.cfg, blocks, intr=self.intr, sides=True)
        return color, depth

    def stop(self):
        pass


def test_selfcal_never_presses_when_pick_fails():
    """設定檔的桌面太高、工具碰不到積木：只試一次就停，絕不往下多壓（實機下壓曾把底座頂起來）。"""
    cfg_true = dict(CFG, z_table=42.8)
    arm = FakeArm((0.0, 0.0, 0.0), cfg_true["z_table"])
    cam = FakeCam(arm, cfg_true)

    def ask(msg):
        if "正下方的桌面" in msg:
            arm.block = arm.tcp()[:2].copy()
    cfg_run = dict(CFG, z_table=52.8)
    with pytest.raises(RuntimeError, match="不會再往下壓"):
        selfcal.SelfCal(arm, cam, cfg_run, ask=ask, log=lambda *_: None, avg=1).run()
    assert min(arm.zs) >= z_pick(cfg_run) - 1e-6
    assert arm.log[-1] in ("release", "ee_off")


def run_sim(err, misalign, turn, effector="gripper", active=False):
    cfg_true = dict(CFG, z_table=42.8, effector=effector)
    arm = FakeArm(err, cfg_true["z_table"], cfg=cfg_true)
    cam = FakeCam(arm, cfg_true)

    def ask(msg):
        if "正下方的桌面" in msg:                                    # 使用者把積木放到工具下的桌上（對不準）
            arm.block = arm.tcp()[:2] + np.array(misalign)
    off = 1.0 if effector == "pump" else 0.0                      # 吸盤：設定檔的桌面高度差 1 mm，剛好碰得到（要量出來）
    cfg_run = dict(CFG, z_table=42.8 - err[2] + off, effector=effector,   # 標定點固定，不跟實機設定檔走
                   selfcal_points=[[160.0, -110.0], [160.0, 0.0], [160.0, 50.0], [200.0, -110.0], [200.0, 0.0],
                                   [210.0, 110.0], [240.0, -110.0], [240.0, 0.0], [240.0, 110.0]])
    sc = selfcal.SelfCal(arm, cam, cfg_run, ask=ask, log=lambda *_: None, avg=1, turn=turn,
                         guess=CALIB_TOP if turn else None, active=active)  # 實機用舊標定當 guess（只用到它的旋轉）
    res = sc.run()
    res["n_points"] = len(sc.points)
    assert min(arm.zs) >= z_pick(cfg_run) - 1e-6                 # 從不低於抓取高度：不往桌面下壓
    R, t = CALIB_TOP
    worst = 0.0
    for o in ([180.0, -60.0], [230.0, 40.0], [170.0, -170.0]):    # 標定沒用到的位置，含放置區
        top = np.array([*o, 42.8 + 20.0])
        cmd = res["R"] @ ((top - t) @ R) + res["t"]               # 相機看到的頂面 → 新標定的手臂指令
        worst = max(worst, np.hypot(*(cmd[:2] + np.array(err[:2]) - o)))   # 照這個指令走，吸盤離積木中心多遠
        assert abs(cmd[2] + err[2] - top[2]) < 1.0
    return res, worst


@pytest.mark.parametrize("effector", ["gripper", "pump"])
@pytest.mark.parametrize("err", [(8.0, -6.0, -3.0), (-12.0, 15.0, 2.0)])
def test_selfcal_simulated(err, effector):
    """手臂有偏差、第一次吸時積木對不準 (5, -4) mm：先轉 ±90° 各放一次量出吸偏的量、到積木正中間重新吸，
    之後每點交替轉 ±90° 再放，標定要對到吸盤本身（偏差被標定吸收）。"""
    res, worst = run_sim(err, (5.0, -4.0), turn=90.0, effector=effector)
    # 假畫面的側面整片是亮紅色，顏色遮罩含側面，中心往相機正下方偏 2～3 mm（見 table.cast）。
    # 實機側面偏暗、下半段大多不在遮罩裡：同一方法 9 點殘差中位數 1.4 mm（2026-12-15）。
    assert res["used"].all() and np.median(res["resid"]) < 3.0
    assert abs(res["z_table"] - (42.8 - err[2])) < 1.0           # 工具要下到的高度＝真的桌面高度扣掉 z 偏差（夾爪：用設定檔）
    assert worst < 3.5
    (h,) = res["hold"].values()
    assert np.hypot(*h) < 1.5                                    # 先自動置中過，之後吸著的積木幾乎在正中間


def test_selfcal_active_points():
    """主動選點（vision/calib/design）：不用固定點，量完 8～12 點自己停，標定一樣準。"""
    res, worst = run_sim((8.0, -6.0, -3.0), (5.0, -4.0), turn=90.0, active=True)
    assert 8 <= res["n_points"] <= 12 and len(res["cam_pts"]) == res["n_points"]
    assert len(set(np.round(res["angles"]) % 180)) >= 2              # 兩種手指方向都用到
    assert worst < 3.5


def test_selfcal_without_turn_keeps_misalignment():
    """不轉就解不出吸偏的量：整個標定偏掉同樣的 6 mm（2026-12-15 實機殘差只有 1.7 mm 卻偏 5～10 mm 的原因）。"""
    res, worst = run_sim((8.0, -6.0, -3.0), (5.0, -4.0), turn=0.0)
    assert np.median(res["resid"]) < 3.0 and worst > 5.0         # 有轉的版本 < 3.5


def test_pick_nearest_none_found_with_guess():
    """相機找不到放下的積木（被手臂擋住）時要回 None 讓流程問使用者，不能崩潰（2026-12-14 實機第 3 點）。"""
    sc = selfcal.SelfCal(None, None, dict(CFG), guess=CALIB)
    assert sc.pick_nearest([], np.array([160.0, 110.0])) is None


def test_default_points_avoid_parked_arm():
    """放置點離停靠位置要夠遠，拍照時才不會被手臂擋住（停靠位置和放置點都看設定檔）。"""
    px, py = CFG["park"][:2]
    points = selfcal.SelfCal(None, None, dict(CFG)).points
    assert points == [tuple(p) for p in CFG["selfcal_points"]]
    assert min(np.hypot(x - px, y - py) for x, y in points) > 70.0


def test_held_top_ignores_floating_light():
    """吸之前那張：手臂底座的綠色電源燈（離桌面約 30 mm、被認成藍色）不能當成積木（2026-12-15 實機）。"""
    cfg = dict(CFG, z_table=42.8)
    color, depth, intr = handeye.synthetic_frame(CALIB, cfg, [("Red", 200.0, 0.0), ("Blue", 200.0, 80.0, 12.0)],
                                                 intr=I1280, sides=True)
    plane = selfcal.camera_plane(intr.cloud_mm(depth))
    find = selfcal.BlockFinder(cfg)
    top, c = find.held_top(color, depth, intr, plane, min_top=0.0, grounded=8.0)
    assert c == "Red" and abs(top - 20.0) < 3.0
    light, ldepth, _ = handeye.synthetic_frame(CALIB, cfg, [("Blue", 200.0, 80.0, 12.0)], intr=I1280, sides=True)
    assert find.held_top(light, ldepth, intr, plane, min_top=0.0) is not None      # 沒有 grounded 會被當成積木
    assert find.held_top(light, ldepth, intr, plane, min_top=0.0, grounded=8.0) is None


def test_on_floor_rejects_raised_surroundings():
    """筆電邊框之類：色塊周圍不是桌面 → 不算放在桌上的積木（2026-12-15 實機誤判）。"""
    H = np.zeros((120, 120))
    mask = np.zeros((120, 120), bool)
    mask[50:70, 50:70] = True
    H[mask] = 25.0
    assert selfcal.BlockFinder.on_floor(mask, H)
    H[30:90, 30:90] = 15.0                    # 周圍整片墊高（鍵盤）
    H[mask] = 25.0
    assert not selfcal.BlockFinder.on_floor(mask, H)


@pytest.mark.parametrize("yaw", [10.0, 30.0, 65.0])
def test_yaw_from_color_not_noisy_depth(yaw):
    """積木角度用彩色遮罩投到頂面算（2026-12-15 實機：深度點算 15.9°、實際 65°，夾爪斜著合上把積木推開）。
    這裡確認彩色算法在看得到側面、深度有雜訊時也準；實機深度的失誤（邊緣混點、平滑）模擬不出來。"""
    cfg = dict(CFG, z_table=42.8)
    color, depth, intr = handeye.synthetic_frame(CALIB_TOP, cfg, [("Red", 190.0, 40.0)], intr=I1280, sides=True, yaw_deg=yaw)
    rng = np.random.default_rng(3)
    depth = (depth + rng.normal(0, 0.005, depth.shape)).astype(np.float32)   # 深度雜訊 ±5 mm
    objs = handeye.HandEyeLocator(handeye.ColorDetector(cfg), CALIB_TOP, cfg).locate(color, depth, intr)
    got = [o for o in objs if o["robot_mm"]]
    assert len(got) == 1
    assert abs((got[0]["yaw_deg"] - yaw + 45) % 90 - 45) < 4


def test_side_face_correction_near_image_edge():
    """相機斜看時積木側面也是紅的，彩色遮罩的中心會被拉向外側；扣掉側面偏差後要回到真正的中心
    （2026-12-16 三次標定離線比較：最左側那一區偏 5～9 mm）。"""
    cfg = dict(CFG, z_table=42.8)
    x, y = 240.0, 40.0
    color, depth, intr = handeye.synthetic_frame(CALIB, cfg, [("Red", x, y)], intr=I1280, sides=True)
    loc = handeye.HandEyeLocator(handeye.ColorDetector(cfg), CALIB, cfg)
    o = next(o for o in loc.locate(color, depth, intr) if o["raw"] == "Red")
    assert np.hypot(o["robot_mm"][0] - x, o["robot_mm"][1] - y) < 1.5
    loc.block_size = None                                   # 不扣側面偏差 → 明顯偏掉
    o = next(o for o in loc.locate(color, depth, intr) if o["raw"] == "Red")
    assert np.hypot(o["robot_mm"][0] - x, o["robot_mm"][1] - y) > 2.0


def test_solve_slide_along_fingers():
    """每點積木沿同一方向（指頭）隨機滑動：slide=True 要解回原本的旋轉平移，垂直方向殘差接近 0。"""
    rng = np.random.default_rng(1)
    n = np.array([0.0, 0.0, -1.0]); d = 400.0
    e1, e2 = selfcal.table_basis(n)
    arm = rng.uniform([110, -150], [260, 200], (14, 2))
    sg = np.array([1, -1] * 7)
    h = np.array([14.0, -1.0]); u = np.array([np.cos(0.07), np.sin(0.07)])
    sl = rng.normal(0, 5, 14)
    a = 0.6; Rm = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); s0 = np.array([180.0, -20.0])
    blk = arm + sg[:, None] * h + sl[:, None] * u
    q = (blk - s0) @ Rm                                          # q @ Rm.T + s0 = blk
    cam = q[:, :1] * e1 + q[:, 1:] * e2 - d * n
    rigid = selfcal.solve((n, d), cam, arm, 0.0, signs=sg, segs=[0] * 14)
    r = selfcal.solve((n, d), cam, arm, 0.0, signs=sg, segs=[0] * 14, slide=True)
    assert np.median(rigid["resid"]) > 2.0 and r["resid"].max() < 0.3
    assert abs(abs(r["slide_dir"] @ u) - 1) < 1e-3
    p = (cam @ r["R"].T + r["t"])[:, :2]
    true = arm + sg[:, None] * h + (sl - sl.mean())[:, None] * u   # 平均滑動量和平移分不開
    assert np.abs((p - true) @ np.array([-u[1], u[0]])).max() < 0.5


def test_solve_turned_recovers_both_directions():
    """夾爪轉 90、0、-90、0 放：積木 = 手臂 + R(c)(h + 滑動 × u)。滑動隨機時也要解回原本的旋轉平移（兩個方向都準），
    h 解回夾爪座標的偏移。只用 ±90° 時沿手指那條線的平移解不出來（2026-12-17 實機撿取偏 20 mm）。"""
    rng = np.random.default_rng(3)
    n = np.array([0.0, 0.0, -1.0]); d = 400.0
    e1, e2 = selfcal.table_basis(n)
    N = 16
    arm = rng.uniform([110, -150], [260, 200], (N, 2))
    cs = np.array([90.0, 0.0, -90.0, 0.0] * 4)
    h = np.array([-0.8, -14.7]); u = np.array([np.cos(0.3), np.sin(0.3)])
    sl = rng.normal(0, 6, N); sl -= sl.mean()
    th = np.radians(cs)
    Rc = np.stack([np.stack([np.cos(th), -np.sin(th)], -1), np.stack([np.sin(th), np.cos(th)], -1)], 1)
    blk = arm + np.einsum("nij,nj->ni", Rc, h + sl[:, None] * u)
    a = 0.6; Rm = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); s0 = np.array([180.0, -20.0])
    q = (blk - s0) @ Rm
    cam = q[:, :1] * e1 + q[:, 1:] * e2 - d * n + rng.normal(0, 0.3, (N, 3)) * [1, 1, 0]
    r = selfcal.solve((n, d), cam, arm, 0.0, segs=[0] * N, slide=True, cs=cs)
    p = (cam @ r["R"].T + r["t"])[:, :2]
    assert np.abs(p - blk).max() < 1.5                      # 兩個方向都準（含加的 0.3 mm 雜訊）
    assert np.linalg.norm(r["hold"][0] - h) < 1.0 and abs(abs(r["slide_dir"] @ u) - 1) < 1e-2
    assert np.median(r["resid"]) < 0.6


def test_pick_nearest_rejects_block_left_at_previous_point():
    """夾爪沒把積木夾回來、空手到下一點：相機只看得到留在上一點的積木，不能把它當成這一點量到的（2026-12-19 實機）。"""
    sc = selfcal.SelfCal(None, None, dict(CFG), guess=CALIB)
    R, t = CALIB
    here = np.array([200.0, 0.0])
    near = ((np.array([*here + [5.0, -3.0], 85.0]) - t) @ R, 20.0)       # 這一點的積木（相機座標）
    far = ((np.array([*here + [0.0, -90.0], 85.0]) - t) @ R, 20.0)       # 上一點留下的
    assert sc.pick_nearest([far, near], here) is near
    assert sc.pick_nearest([far], here) is None
