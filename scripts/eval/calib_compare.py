"""標定估計比較（docs/標定演算法設計.md 第 6 節，離線）：現行 solve_turned vs 新的穩健加權估計（vision/calib）。
跑之前凍結（eval/frozen/frozen_calib_v1.txt）：合成資料的產生方式、指標、門檻都寫在這裡，看結果後不改。

    .venv\\Scripts\\python.exe scripts\\eval\\calib_compare.py            # 合成 200 次＋實測資料留一法

合成資料：用 2026-12-17 實測標定（out/selfcal_20261217_180229.npz）的相機幾何當真值，標定點與夾爪角度同 config，
  指尖偏移 h ≈ (6.1, −15.0) ± 1 mm、手指方向 ± 5°；
  滑動 sᵢ ~ N(0, 4 mm)，10% 的點改成 ±12 mm（滑很多）；
  量測雜訊：0.8 mm ×（距離／420 mm），沿視線方向再放大 1／cos(入射角)；20% 的次數加一個 8 mm 的壞點。
指標（真值已知）：撿取區每 10 mm 一點、加上各放置格，夾爪角度 −45～45° 取 7 個，
  「手臂指令誤差」＝｜用估計值算的指令 − 用真值算的指令｜；每次取 95 百分位（p95）。
門檻（全部要過，新方法才算比較好）：
  1. 新方法 p95 的中位數 ≤ 現行方法；2. 新方法 p95 的 90 百分位 ≤ 現行方法；
  3. 新方法「預測 p95／實際 p95」的中位數在 0.67～1.5（不確定度估得合理）；
  4. 實測 15 點留一法（不扣滑動的整體誤差）中位數：新方法 ≤ 現行 + 0.3 mm。
"""
import math
import sys

import numpy as np

from eco_robot.paths import OUT
from eco_robot.vision import handeye, selfcal
from eco_robot.vision.calib import estimate, verify

CFG = handeye.load_config()
REAL = np.load(OUT / "selfcal_20261217_180229.npz", allow_pickle=True)
ZT = float(CFG["z_table"])
PTS = np.array(CFG["selfcal_points"], float)
ANG = np.array([CFG["selfcal_angles"][i % len(CFG["selfcal_angles"])] for i in range(len(PTS))], float)
R0, T0, N0, D0 = REAL["R"], REAL["t"], REAL["plane_n"], float(REAL["plane_d"])
CG = np.linspace(-45, 45, 7)


def rot(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def to_cam(xy, z):
    """手臂座標（真值標定）→ 相機座標。"""
    P = np.c_[np.atleast_2d(xy), np.full(len(np.atleast_2d(xy)), z)]
    return (P - T0) @ R0


def targets():
    xs = [(x, y) for x in range(60, 300, 10) for y in range(-300, 300, 10) if handeye.in_area(CFG["pick_area"], x, y)]
    xs += [c for cs in CFG["drop_cells"].values() for c in cs]
    return np.array(xs, float)


TGT = targets()
TGT_CAM = to_cam(TGT, ZT + 20.0)


def cmd_err(R, t, h, h_true):
    """每個目標點、每個夾爪角度的指令誤差，取角度平均 → 每點一個值。"""
    est = (TGT_CAM @ R.T + t)[:, :2]
    e = []
    for c in CG:
        e.append(np.linalg.norm((est - rot(c) @ h) - (TGT - rot(c) @ h_true), axis=1))
    return np.mean(e, axis=0)


def noise_cov(cam):
    """量測雜訊（相機座標的桌面平面基底）：0.8 mm × 距離／420，沿視線方向放大 1／cos。"""
    e1, e2 = selfcal.table_basis(N0)
    out = []
    for p in cam:
        z = np.linalg.norm(p)
        cosv = abs(p @ N0) / z
        v = np.array([p @ e1, p @ e2]); v /= np.linalg.norm(v)
        s = 0.8 * z / 420.0
        out.append(s * s * (np.eye(2) + (1 / cosv ** 2 - 1) * np.outer(v, v)))
    return np.array(out)


def synth(rng):
    h = np.array([6.1, -15.0]) + rng.normal(0, 1.0, 2)
    a = math.radians(126.5 + rng.normal(0, 5.0))
    u = np.array([math.cos(a), math.sin(a)])
    s = rng.normal(0, 4.0, len(PTS))
    big = rng.random(len(PTS)) < 0.10
    s[big] = rng.uniform(-12, 12, big.sum())
    blk = np.array([p + rot(c) @ (h + si * u) for p, c, si in zip(PTS, ANG, s)])
    cam = to_cam(blk, ZT + 20.0)
    e1, e2 = selfcal.table_basis(N0)
    C = noise_cov(cam)
    nz = np.array([rng.multivariate_normal([0, 0], c) for c in C])
    if rng.random() < 0.20:
        k = rng.integers(len(PTS)); d = rng.normal(0, 1, 2); nz[k] += 8.0 * d / np.linalg.norm(d)
    cam = cam + nz[:, :1] * e1 + nz[:, 1:] * e2
    return cam, h


def old_fit(cam):
    r = selfcal.solve((N0, D0), cam, PTS, ZT, max_resid=6.0, slide=True, cs=ANG, segs=[0] * len(PTS))
    return r["R"], r["t"], r["hold"][0]


def new_fit(cam):
    f = estimate.fit((N0, D0), cam, PTS, ANG, ZT, cfg=CFG)
    return f


def main(runs=200, seed=20261218):
    rng = np.random.default_rng(seed)
    po, pn, ratio = [], [], []
    for _ in range(runs):
        cam, h = synth(rng)
        R, t, ho = old_fit(cam)
        po.append(np.percentile(cmd_err(R, t, ho, h), 95))
        f = new_fit(cam)
        act = cmd_err(f.R, f.t, f.h[0], h)
        pn.append(np.percentile(act, 95))
        pred = verify.predicted_tre(f, TGT_CAM, CG)
        ratio.append(np.percentile(pred, 95) / pn[-1])
    po, pn, ratio = map(np.array, (po, pn, ratio))
    print("合成 %d 次：p95 中位數 現行 %.2f mm、新 %.2f mm；p95 的 90 百分位 現行 %.2f、新 %.2f；預測／實際 中位數 %.2f"
          % (runs, np.median(po), np.median(pn), np.percentile(po, 90), np.percentile(pn, 90), np.median(ratio)))
    cam, arm = REAL["cam_pts"], REAL["arm_xy"]
    lo = verify.loo(lambda m: old_fit_sub(cam[m], arm[m], ANG[m]), cam, arm, ANG)
    ln = verify.loo(lambda m: (lambda f: (f.R, f.t, f.h[0]))(estimate.fit((N0, D0), cam[m], arm[m], ANG[m], ZT, cfg=CFG)), cam, arm, ANG)
    print("實測 15 點留一法（不扣滑動的整體誤差）中位數：現行 %.2f mm、新 %.2f mm；最大 現行 %.2f、新 %.2f"
          % (np.median(lo), np.median(ln), lo.max(), ln.max()))
    ok = [np.median(pn) <= np.median(po), np.percentile(pn, 90) <= np.percentile(po, 90),
          0.67 <= np.median(ratio) <= 1.5, np.median(ln) <= np.median(lo) + 0.3]
    print("門檻：", ["過" if x else "沒過" for x in ok], "→", "新方法較好" if all(ok) else "新方法沒有全部過")
    return all(ok)


def old_fit_sub(cam, arm, ang):
    r = selfcal.solve((N0, D0), cam, arm, ZT, max_resid=6.0, slide=True, cs=ang, segs=[0] * len(arm))
    return r["R"], r["t"], r["hold"][0]


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
