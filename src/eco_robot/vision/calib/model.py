"""
標定的觀測模型與雜訊模型（docs/標定演算法設計.md 第 3 節）
================================================================
桌面法向量由深度擬合固定，相機點投到桌面基底（selfcal.table_basis）成 2D 的 qᵢ。第 i 點：

    R(φ) qᵢ + t  ＝  aᵢ + R(cᵢ)(h_g + sᵢ u(α))  ＋ 雜訊

aᵢ：手臂放下時的指令 (x, y)；cᵢ：夾爪轉角（相對 orientation.c，乘上 c_sign）；
h_g：第 g 段夾起時積木在夾爪座標的位置（含指尖偏移）；u(α)：手指方向；sᵢ：這次放下沿手指滑了多少。
參數向量 θ ＝ [φ, tx, ty, α, h_0x, h_0y, h_1x, …, s_1 … s_N]。
"""
import math

import numpy as np


def rot(a):
    """平面旋轉矩陣（弧度）。"""
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def drot(a):
    """d rot(a) / da。"""
    c, s = math.cos(a), math.sin(a)
    return np.array([[-s, -c], [c, -s]])


class Layout:
    """參數向量的排列：前 4 個全域（φ, tx, ty, α）、每段 2 個 h、每點 1 個滑動量。"""

    def __init__(self, n, segs):
        self.n = n
        self.segs = np.asarray(segs, int)
        self.seg_ids = sorted(set(self.segs.tolist()))
        self.k = len(self.seg_ids)
        self.h0 = 4
        self.s0 = 4 + 2 * self.k
        self.size = self.s0 + n

    def h_index(self, g):
        j = self.seg_ids.index(g)
        return self.h0 + 2 * j

    def unpack(self, th):
        phi, tx, ty, alpha = th[:4]
        h = {g: th[self.h_index(g):self.h_index(g) + 2] for g in self.seg_ids}
        return phi, np.array([tx, ty]), alpha, h, th[self.s0:]


def residuals(th, lay, q, a, cs_rad):
    """每點的殘差 rᵢ（2D，手臂座標 mm）和對參數的雅可比 Jᵢ（N × 2 × size）。"""
    phi, t, alpha, h, s = lay.unpack(th)
    R, dR = rot(phi), drot(phi)
    u, du = np.array([math.cos(alpha), math.sin(alpha)]), np.array([-math.sin(alpha), math.cos(alpha)])
    r = np.zeros((lay.n, 2))
    J = np.zeros((lay.n, 2, lay.size))
    for i in range(lay.n):
        Rc = rot(cs_rad[i])
        g = lay.segs[i]
        hi = lay.h_index(g)
        r[i] = R @ q[i] + t - a[i] - Rc @ (h[g] + s[i] * u)
        J[i, :, 0] = dR @ q[i]
        J[i, :, 1:3] = np.eye(2)
        J[i, :, 3] = -Rc @ (s[i] * du)
        J[i, :, hi:hi + 2] = -Rc
        J[i, :, lay.s0 + i] = -Rc @ u
    return r, J


def noise_cov(cam, n, e1, e2, sigma0=0.8, z_ref=420.0):
    """每點量測雜訊的共變異數（相機的桌面基底，mm²）：sigma0 ×（距離／z_ref），沿視線在桌面上的方向放大 1／cos(入射角)。
    斜看時積木在畫面上被拉長，中心沿視線方向比較不準；遠處像素對應的 mm 多。"""
    out = []
    for p in np.asarray(cam, float):
        z = float(np.linalg.norm(p))
        cosv = max(abs(float(p @ n)) / z, 0.2)
        v = np.array([p @ e1, p @ e2])
        v = v / (np.linalg.norm(v) or 1.0)
        s = sigma0 * z / z_ref
        out.append(s * s * (np.eye(2) + (1.0 / cosv ** 2 - 1.0) * np.outer(v, v)))
    return np.array(out)
