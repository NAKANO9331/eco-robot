"""
穩健加權估計（docs/標定演算法設計.md 第 4 節第 4 層）
====================================================
最小化  Σᵢ wᵢ‖rᵢ‖²_{Σᵢ⁻¹}  ＋  Σᵢ sᵢ² / σ_s²：
- Σᵢ：每點的量測雜訊（model.noise_cov：遠處、斜看的點不準，自動降權）；
- wᵢ：Huber 權重（馬氏距離超過 huber 倍標準差就降權），取代「殘差超過 6 mm 一律剔除」；
- 滑動量先驗 σ_s：沒有它，「沿手指方向的標定誤差」和「滑動」分不開（2026-12-17 實機：殘差 0.6 mm，撿取偏 20 mm）。
Levenberg–Marquardt，從 selfcal.solve_turned 的結果起步；收斂後給參數的共變異數 P（第 3、5 層用）。
"""
import math
from dataclasses import dataclass, field

import numpy as np

from eco_robot.vision import selfcal
from eco_robot.vision.calib import model

DEFAULTS = dict(sigma0_mm=0.8, z_ref_mm=420.0, slide_sigma_mm=4.0, huber=2.5, iters=60, weak_weight=0.2)


@dataclass
class Fit:
    R: np.ndarray                     # 3×3：手臂 = R · 相機 + t（同 hand_eye_calib.npz）
    t: np.ndarray
    h: dict                           # 段 → 指尖偏移（夾爪座標 mm，c = 0 時）
    u: np.ndarray                     # 手指方向（夾爪座標）
    slides: np.ndarray                # 每點滑動量 mm
    weights: np.ndarray               # 每點 Huber 權重（< weak_weight 是可疑的點）
    resid: np.ndarray                 # 每點殘差 mm（已扣滑動）
    mahal: np.ndarray                 # 每點馬氏距離
    P: np.ndarray                     # 參數共變異數（model.Layout 排列）
    layout: model.Layout
    theta: np.ndarray
    basis: tuple                      # (n, e1, e2, d)：相機的桌面基底
    z_table: float
    scale: float = 1.0                # 雜訊的整體倍率（殘差估出來，≥ 1）
    info: np.ndarray = None           # 資訊矩陣（含先驗、已乘上 1／scale²）：點太少時 P 數值上不可靠，選點改用它
    notes: list = field(default_factory=list)

    def to_arm(self, cam):
        return (np.asarray(cam, float) @ self.R.T + self.t)[..., :2]


def _conf(cfg):
    c = dict(DEFAULTS)
    extra = (cfg or {}).get("calib_fit", {})          # config/handeye.json 的 calib_fit（calib 已經是標定檔路徑）
    c.update(extra if isinstance(extra, dict) else {})
    return c


def fit(plane_cam, cam_pts, arm_xy, cs_deg, z_table, segs=None, cfg=None, c_sign=None, init=None):
    """cam_pts：積木頂面中心（相機座標 N×3）；arm_xy：放下時的手臂指令；cs_deg：每點夾爪轉角（度，相對 orientation.c）。"""
    c = _conf(cfg)
    if c_sign is None:
        c_sign = float((cfg or {}).get("gripper", {}).get("c_sign", 1.0))
    n, d = plane_cam
    n = np.asarray(n, float)
    e1, e2 = selfcal.table_basis(n)
    cam = np.asarray(cam_pts, float)
    a = np.asarray(arm_xy, float)
    N = len(cam)
    q = np.stack([cam @ e1, cam @ e2], 1)
    segs = np.zeros(N, int) if segs is None else np.asarray(segs, int)
    cs = np.radians(c_sign * np.asarray(cs_deg, float))
    lay = model.Layout(N, segs)
    th = init if init is not None else _init(q, a, cs_deg, segs, lay, c_sign)
    S = model.noise_cov(cam, n, e1, e2, c["sigma0_mm"], c["z_ref_mm"])
    prior = np.zeros(lay.size)
    prior[lay.s0:] = 1.0 / c["slide_sigma_mm"] ** 2
    lam, w = 1e-3, np.ones(N)

    def cost(th, w):
        r, J = model.residuals(th, lay, q, a, cs)
        R = model.rot(th[0])
        Si = np.array([np.linalg.inv(R @ Sk @ R.T) for Sk in S])   # 雜訊在相機基底，殘差在手臂座標
        m2 = np.einsum("ni,nij,nj->n", r, Si, r)
        return float(np.sum(w * m2) + np.sum(prior * th ** 2)), r, J, Si, m2

    for _ in range(c["iters"]):
        f0, r, J, Si, m2 = cost(th, w)
        md = np.sqrt(m2)
        w = np.where(md <= c["huber"], 1.0, c["huber"] / np.maximum(md, 1e-9))
        f0, r, J, Si, m2 = cost(th, w)
        H = np.einsum("n,nai,nab,nbj->ij", w, J, Si, J) + np.diag(prior)
        g = np.einsum("n,nai,nab,nb->i", w, J, Si, r) + prior * th
        improved = False
        for _ in range(10):
            step = -np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), g)
            f1 = cost(th + step, w)[0]
            if f1 < f0:
                th, lam, improved = th + step, max(lam / 3, 1e-7), True
                break
            lam *= 4
        if not improved or np.abs(step).max() < 1e-7:
            break
    f0, r, J, Si, m2 = cost(th, w)
    md = np.sqrt(m2)
    H = np.einsum("n,nai,nab,nbj->ij", w, J, Si, J) + np.diag(prior)
    dof = max(2 * N - 4 - 2 * lay.k, 1)
    scale = max(1.0, float(np.sum(w * m2) / dof))
    P = np.linalg.inv(H) * scale
    phi, t2, alpha, h, s = lay.unpack(th)
    R2 = model.rot(phi)
    Rm = np.vstack([R2 @ np.vstack([e1, e2]), n])
    tv = np.array([t2[0], t2[1], d + z_table])
    out = Fit(R=Rm, t=tv, h={g: np.array(v) for g, v in h.items()}, u=np.array([math.cos(alpha), math.sin(alpha)]),
              slides=np.array(s), weights=w, resid=np.linalg.norm(r, axis=1), mahal=md, P=P, layout=lay, theta=th,
              basis=(n, e1, e2, d), z_table=z_table, scale=math.sqrt(scale), info=H / scale)
    weak = np.flatnonzero(w < c["weak_weight"])
    if len(weak):
        out.notes.append("可疑的點（權重 < %.1f）：%s" % (c["weak_weight"], ", ".join(str(i + 1) for i in weak)))
    return out


def _init(q, a, cs_deg, segs, lay, c_sign):
    """起始值：現行的 solve_turned（交替法）。"""
    rot2, s2, _, _, hold, u, sl = selfcal.solve_turned(q, a, cs_deg, segs, True, None, c_sign)
    th = np.zeros(lay.size)
    th[0] = math.atan2(rot2[1, 0], rot2[0, 0])
    th[1:3] = s2
    th[3] = math.atan2(u[1], u[0])
    for g in lay.seg_ids:
        i = lay.h_index(g)
        th[i:i + 2] = hold[g]
    th[lay.s0:] = sl
    return th
