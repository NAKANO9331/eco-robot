"""第 3 層主動選點的比較（docs/標定演算法設計.md 第 6 節，離線）：固定 15 點 vs 主動選點（vision/calib/design）。
跑之前凍結（v1：eval/frozen/frozen_calib_design_v1.txt；v2：frozen_calib_design_v2.txt，只換種子）：合成資料、指標、門檻都寫在這裡，看結果後不改。
  python …calib_design_compare.py v2   # v2：種子 20261220（v1 是 20261219，已看過結果）

    .venv\\Scripts\\python.exe scripts\\eval\\calib_design_compare.py

合成資料：同 calib_compare.py（2026-12-17 實測相機幾何當真值；h ≈ (6.1, −15.0) ± 1 mm、手指方向 ± 5°；
  滑動 N(0, 4 mm)，10% 的點 ±12 mm；量測雜訊 0.8 mm × 距離／420、沿視線放大 1／cos；20% 的次數有一點偏 8 mm）。
兩邊都用新的穩健加權估計（vision/calib/estimate），差別只在「放哪幾點、用什麼角度」：
  固定：config 的 selfcal_points 15 點、selfcal_angles 輪流；
  主動：design.Planner：先選 4 點，之後每次選一點，到 Planner 說停為止（最多 12 點）。
  主動選點只看得到估計值（不知道真值），選完一點才「量」那一點。
指標：同 calib_compare.py（撿取區每 10 mm、各放置格，夾爪角度 −45～45° 取 7 個，手臂指令誤差的 p95）。
門檻（全部要過）：
  1. 主動選點的點數中位數 ≤ 10；
  2. p95 的中位數：主動 ≤ 固定 15 點 ＋ 0.5 mm；
  3. p95 的 90 百分位：主動 ≤ 固定 15 點 ＋ 0.8 mm；
  4. 主動選點最後「預測 p95／實際 p95」的中位數在 0.67～1.5。
"""
import math
import sys

import numpy as np

from eco_robot.paths import OUT
from eco_robot.vision import handeye, selfcal
from eco_robot.vision.calib import design, estimate

CFG = handeye.load_config()
REAL = np.load(OUT / "selfcal_20261217_180229.npz", allow_pickle=True)
ZT = float(CFG["z_table"])
PTS = np.array(CFG["selfcal_points"], float)
ANG = np.array([CFG["selfcal_angles"][i % len(CFG["selfcal_angles"])] for i in range(len(PTS))], float)
R0, T0, N0, D0 = REAL["R"], REAL["t"], REAL["plane_n"], float(REAL["plane_d"])
E1, E2 = selfcal.table_basis(N0)
CG = np.linspace(-45, 45, 7)


def rot(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def to_cam(xy, z):
    P = np.c_[np.atleast_2d(xy), np.full(len(np.atleast_2d(xy)), z)]
    return (P - T0) @ R0


TGT = np.array([(x, y) for x in range(60, 300, 10) for y in range(-300, 300, 10) if handeye.in_area(CFG["pick_area"], x, y)]
               + [c for cs in CFG["drop_cells"].values() for c in cs], float)
TGT_CAM = to_cam(TGT, ZT + 20.0)


def cmd_err(R, t, h, h_true):
    est = (TGT_CAM @ R.T + t)[:, :2]
    return np.mean([np.linalg.norm((est - rot(c) @ h) - (TGT - rot(c) @ h_true), axis=1) for c in CG], axis=0)


class World:
    """一次合成實驗的真值：量某一點（指令、角度）→ 相機看到的積木頂面中心。"""

    def __init__(self, rng):
        self.rng = rng
        self.h = np.array([6.1, -15.0]) + rng.normal(0, 1.0, 2)
        a = math.radians(126.5 + rng.normal(0, 5.0))
        self.u = np.array([math.cos(a), math.sin(a)])
        self.bad_at = int(rng.integers(0, 12)) if rng.random() < 0.20 else -1
        self.k = 0

    def measure(self, xy, c):
        rng = self.rng
        s = rng.uniform(-12, 12) if rng.random() < 0.10 else rng.normal(0, 4.0)
        blk = np.asarray(xy, float) + rot(c) @ (self.h + s * self.u)
        cam = to_cam(blk, ZT + 20.0)[0]
        z = np.linalg.norm(cam); cosv = abs(cam @ N0) / z
        v = np.array([cam @ E1, cam @ E2]); v /= np.linalg.norm(v)
        sd = 0.8 * z / 420.0
        C = sd * sd * (np.eye(2) + (1 / cosv ** 2 - 1) * np.outer(v, v))
        nz = rng.multivariate_normal([0, 0], C)
        if self.k == self.bad_at:
            d = rng.normal(0, 1, 2); nz = nz + 8.0 * d / np.linalg.norm(d)
        self.k += 1
        return cam + nz[0] * E1 + nz[1] * E2


def run_fixed(world):
    cam = np.array([world.measure(p, c) for p, c in zip(PTS, ANG)])
    f = estimate.fit((N0, D0), cam, PTS, ANG, ZT, cfg=CFG)
    return f, len(PTS)


def run_active(world):
    intr = handeye.Intrinsics.from_dict({"width": 1280, "height": 720, "fx": 655.15, "fy": 654.34, "ppx": 624.31, "ppy": 375.21})
    plan = design.Planner(CFG, (R0, T0, (N0, D0)), intr, TGT, CG)   # 先前的標定當粗估（實機也是用上一次的標定）
    pts, angs, cams = [], [], []
    for xy, c in plan.initial():
        pts.append(xy); angs.append(c); cams.append(world.measure(xy, c))
    f = estimate.fit((N0, D0), np.array(cams), np.array(pts), np.array(angs), ZT, cfg=CFG)
    while True:
        step = plan.next(f)
        if step is None:
            break
        xy, c = step
        pts.append(xy); angs.append(c); cams.append(world.measure(xy, c))
        f = estimate.fit((N0, D0), np.array(cams), np.array(pts), np.array(angs), ZT, cfg=CFG)
    return f, len(pts), plan.predicted_p95(f)


def main(runs=200, seed=20261219):
    rng = np.random.default_rng(seed)
    pf, pa, na, ratio = [], [], [], []
    for _ in range(runs):
        state = rng.bit_generator.state
        w = World(rng)
        f, _ = run_fixed(w)
        pf.append(np.percentile(cmd_err(f.R, f.t, f.h[0], w.h), 95))
        rng.bit_generator.state = state                 # 同一組真值（h、u）給主動選點
        w2 = World(rng)
        g, n, pred = run_active(w2)
        a = np.percentile(cmd_err(g.R, g.t, g.h[0], w2.h), 95)
        pa.append(a); na.append(n); ratio.append(pred / a)
    pf, pa, na, ratio = map(np.array, (pf, pa, na, ratio))
    print("合成 %d 次：點數 固定 15、主動 中位數 %d（%d～%d）；p95 中位數 固定 %.2f、主動 %.2f mm；p95 的 90 百分位 固定 %.2f、主動 %.2f；"
          "預測／實際 中位數 %.2f；估計時間 固定約 %d 分、主動約 %d 分"
          % (runs, np.median(na), na.min(), na.max(), np.median(pf), np.median(pa), np.percentile(pf, 90), np.percentile(pa, 90),
             np.median(ratio), round(15 * 80 / 60), round(np.median(na) * 80 / 60)))
    ok = [np.median(na) <= 10, np.median(pa) <= np.median(pf) + 0.5, np.percentile(pa, 90) <= np.percentile(pf, 90) + 0.8,
          0.67 <= np.median(ratio) <= 1.5]
    print("門檻：", ["過" if x else "沒過" for x in ok], "→", "主動選點可用" if all(ok) else "主動選點沒有全部過")
    return all(ok)


if __name__ == "__main__":
    sys.exit(0 if main(seed=20261220 if "v2" in sys.argv else 20261219) else 1)
