"""
標定驗收：看撿取誤差（TRE），不看殘差（docs/標定演算法設計.md 第 4 節第 5 層）
=========================================================================
Fitzpatrick：標定點的殘差和實際目標的誤差沒有相關性（2026-12-17 實機：殘差 0.6 mm，撿取偏 20 mm）。
- predicted_tre：用參數共變異數 P，預測撿取區每個點的手臂指令誤差（夾爪角度平均）；
- loo：拿掉一點重解，預測那一點的積木位置，算「不扣滑動」的整體誤差（撿取時真正會偏的量）。
"""
import math

import numpy as np

from eco_robot.vision.calib import model


def predicted_tre(fit, cam_targets, cs_deg, c_sign=1.0, seg=0):
    """每個目標點（相機座標）預測的指令誤差 mm：夾起時的指令 ＝ R q ＋ t − R(c) h，對 φ、t、h 的不確定度傳播。"""
    lay, th, P = fit.layout, fit.theta, fit.P
    n, e1, e2, _ = fit.basis
    cam = np.asarray(cam_targets, float)
    q = np.stack([cam @ e1, cam @ e2], 1)
    hi = lay.h_index(seg)
    idx = [0, 1, 2, hi, hi + 1]
    Pg = P[np.ix_(idx, idx)]
    dR = model.drot(th[0])
    out = np.zeros(len(q))
    for c in cs_deg:
        Rc = model.rot(math.radians(c_sign * c))
        for k, qk in enumerate(q):
            G = np.zeros((2, 5))
            G[:, 0] = dR @ qk
            G[:, 1:3] = np.eye(2)
            G[:, 3:5] = -Rc
            out[k] += float(np.trace(G @ Pg @ G.T))
    return np.sqrt(out / len(cs_deg))


def loo(fit_fn, cam_pts, arm_xy, cs_deg, c_sign=1.0):
    """fit_fn(mask) → (R, t, h)：只用 mask 的點標定。回傳每點「不扣滑動」的預測誤差 mm：
    ｜R qᵢ ＋ t − aᵢ − R(cᵢ) h｜（積木實際落點和用標定算出的指尖位置差多少）。"""
    cam, arm = np.asarray(cam_pts, float), np.asarray(arm_xy, float)
    N = len(cam)
    out = np.zeros(N)
    for i in range(N):
        m = np.arange(N) != i
        R, t, h = fit_fn(m)
        p = (cam[i] @ R.T + t)[:2]
        out[i] = np.linalg.norm(p - arm[i] - model.rot(math.radians(c_sign * cs_deg[i])) @ h)
    return out
