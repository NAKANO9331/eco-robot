"""
主動選點（docs/標定演算法設計.md 第 4 節第 3 層）
================================================
依據：Fitzpatrick（點分散、涵蓋工作區）、可觀測性指標（Nahvi & Hollerbach）、Next-Best-View（Yang 等 2023）。

- 候選點：撿取區 grid_mm 網格，離底座 reach 範圍內、相機看得到（投影離畫面邊 margin_px 以上），每點三種夾爪角度。
- 起始：在粗估的參數（上一次的標定、設定的指尖偏移）下，貪心挑 start 點讓資訊矩陣行列式最大（D-optimal）。
- 之後每量完一點：用估計（estimate.fit）的共變異數 P，挑「加進去之後撿取誤差 p95 降最多」的下一點；
  預測 p95 ≤ stop_p95、點數到 max_points、或連續 patience 點改善 < min_gain，就停。
滑動量 sᵢ 每點一個（先驗 σ_s），所以新的一點對全域參數的資訊是邊際化後的 Gᵀ(Σ ＋ σ_s² b bᵀ)⁻¹ G。
全域參數順序同 model.Layout：[φ, tx, ty, α, hx, hy]（單一段）。
"""
import math

import numpy as np

from eco_robot.vision import handeye, selfcal
from eco_robot.vision.calib import estimate, model

# 停止條件：2026-12-19 v1 驗證（stop 2.0）停太早沒過；用開發種子比較後改成 1.5 mm、至少 8 點，再用 v2（新種子）驗證
DEFAULTS = dict(max_points=12, min_points=8, start=4, stop_p95=1.5, min_gain=0.05, patience=2, suspicious_weight=0.0,
                # reach 上限 245：(260, 20) 這種伸到 260 mm 的點，放下後回來夾常夾到側邊或空抓（2026-12-19 實機連兩次）
                grid_mm=20.0, reach=[145.0, 245.0], park_clearance_mm=110.0,
                margin_px=40.0, angles=[90.0, 0.0, -90.0], min_spacing_mm=30.0,
                prior_sigma=dict(phi=0.2, t=50.0, alpha=0.5, h=20.0))


GRASP = list(np.linspace(-45, 45, 7))     # 夾取時可能的夾爪角度（積木角 − yaw0，取 ±45° 內）


def targets(cfg, step=10):
    """要讓它準的地方：撿取區每 step mm 一點，加上全部放置格。"""
    xs = [(x, y) for x in range(60, 300, step) for y in range(-300, 300, step) if handeye.in_area(cfg["pick_area"], x, y)]
    return np.array(xs + [c for cs in cfg.get("drop_cells", {}).values() for c in cs], float)


class Planner:
    def __init__(self, cfg, guess, intr, targets_xy, grasp_angles, c_sign=None):
        """guess：(R, t, (n, d)) 上一次的標定（只用來估哪些點看得到、雜訊大小、起始的參數）。
        targets_xy：要讓它準的地方（撿取區網格、放置格）；grasp_angles：夾取時可能的夾爪角度。"""
        self.cfg = cfg
        self.c = dict(DEFAULTS)
        self.c.update((cfg.get("calib_fit", {}) or {}).get("design", {}))
        self.est = dict(estimate.DEFAULTS)
        self.est.update({k: v for k, v in (cfg.get("calib_fit", {}) or {}).items() if k in estimate.DEFAULTS})
        self.c_sign = float(cfg.get("gripper", {}).get("c_sign", 1.0)) if c_sign is None else c_sign
        R, t, (n, d) = guess
        self.R0, self.t0, self.n = np.asarray(R, float), np.asarray(t, float), np.asarray(n, float)
        self.e1, self.e2 = selfcal.table_basis(self.n)
        self.intr = intr
        self.zt = float(cfg["z_table"])
        self.targets = np.asarray(targets_xy, float)
        self.cg = list(grasp_angles)
        m = self.R0[:2, :] @ np.c_[self.e1, self.e2]
        h0 = np.asarray(cfg.get("gripper", {}).get("tcp_offset", [0.0, 0.0]), float)
        self.theta0 = np.array([math.atan2(m[1, 0], m[0, 0]), self.t0[0], self.t0[1], 0.0, h0[0], h0[1]])
        ps = self.c["prior_sigma"]
        self.prior = np.diag(1.0 / np.array([ps["phi"], ps["t"], ps["t"], ps["alpha"], ps["h"], ps["h"]]) ** 2)
        self.cands = self._candidates()
        self.used = []
        self.failed = []                    # 相機沒看到積木的點（反光、被擋）：附近不再選
        self.history = []

    # ---------------------------------------------------------------- 候選點
    def _candidates(self):
        g, lo, hi = self.c["grid_mm"], self.c["reach"][0], self.c["reach"][1]
        park = np.asarray(self.cfg.get("park", [0.0, 0.0])[:2], float)
        out = []
        for x in np.arange(-100, 320, g):
            for y in np.arange(-320, 320, g):
                if not (lo <= math.hypot(x, y) <= hi) or not handeye.in_area(self.cfg["pick_area"], x, y):
                    continue
                if math.hypot(x - park[0], y - park[1]) < self.c["park_clearance_mm"]:   # 停著的手臂擋住相機（2026-12-19 實機第 7 點）
                    continue
                for c in self.c["angles"]:
                    blk = np.array([x, y]) + model.rot(math.radians(self.c_sign * c)) @ self.theta0[4:6]
                    if self._visible(blk):
                        out.append((float(x), float(y), float(c)))
        return out

    def _cam(self, xy, z=None):
        P = np.c_[np.atleast_2d(xy), np.full(len(np.atleast_2d(xy)), self.zt + 20.0 if z is None else z)]
        return (P - self.t0) @ self.R0

    def _visible(self, xy):
        p = self._cam(xy)[0]
        if p[2] <= 0:
            return False
        u = self.intr.fx * p[0] / p[2] + self.intr.ppx
        v = self.intr.fy * p[1] / p[2] + self.intr.ppy
        m = self.c["margin_px"]
        return m <= u <= self.intr.width - m and m <= v <= self.intr.height - m

    # ---------------------------------------------------------------- 資訊與誤差
    def _point_info(self, th, x, y, c):
        """一點（指令 x, y、角度 c）對全域參數的資訊（已邊際化滑動量）。"""
        phi, t, alpha, h = th[0], th[1:3], th[3], th[4:6]
        R, dR = model.rot(phi), model.drot(phi)
        Rc = model.rot(math.radians(self.c_sign * c))
        u = np.array([math.cos(alpha), math.sin(alpha)])
        blk = np.array([x, y]) + Rc @ h
        q = R.T @ (blk - t)
        G = np.zeros((2, 6))
        G[:, 0] = dR @ q
        G[:, 1:3] = np.eye(2)
        G[:, 4:6] = -Rc
        b = -Rc @ u
        cam = self._cam(blk)
        Sq = model.noise_cov(cam, self.n, self.e1, self.e2, self.est["sigma0_mm"], self.est["z_ref_mm"])[0]
        S = R @ Sq @ R.T + self.est["slide_sigma_mm"] ** 2 * np.outer(b, b)
        return G.T @ np.linalg.solve(S, G)

    def _tre_mats(self, th):
        """每個目標點的 M_k，預測誤差² ＝ ⟨M_k, P⟩（夾爪角度平均）。"""
        phi, t, h = th[0], th[1:3], th[4:6]
        R, dR = model.rot(phi), model.drot(phi)
        M = np.zeros((len(self.targets), 6, 6))
        for c in self.cg:
            Rc = model.rot(math.radians(self.c_sign * c))
            q = (self.targets - t) @ R           # 目標積木位置 → 相機的桌面座標（R.T @ (x − t)）
            for k in range(len(self.targets)):
                G = np.zeros((2, 6))
                G[:, 0] = dR @ q[k]
                G[:, 1:3] = np.eye(2)
                G[:, 4:6] = -Rc
                M[k] += G.T @ G
        return M / len(self.cg)

    @staticmethod
    def _p95(M, P):
        return float(np.percentile(np.sqrt(np.maximum(np.einsum("kij,ij->k", M, P), 0)), 95))

    def _global_info(self, fit):
        """全域參數 [φ, tx, ty, α, h（目前這段）] 的資訊矩陣：把其他參數（滑動量、其他段的 h）用 Schur 補數消掉，再加上粗估的先驗。
        點太少（例如起始 4 點有一點沒看到）時 fit.P 數值上會爆掉（2026-12-19 實機：3 點時預測誤差算成 0.0），所以不直接用 P。"""
        lay = fit.layout
        hi = lay.h_index(max(lay.seg_ids))
        g = [0, 1, 2, 3, hi, hi + 1]
        o = [i for i in range(lay.size) if i not in g]
        H = fit.info if fit.info is not None else np.linalg.inv(fit.P)
        A, B, C = H[np.ix_(g, g)], H[np.ix_(g, o)], H[np.ix_(o, o)]
        Ig = A - B @ np.linalg.solve(C, B.T) if o else A
        th = np.array([fit.theta[0], fit.theta[1], fit.theta[2], fit.theta[3], fit.theta[hi], fit.theta[hi + 1]])
        return 0.5 * (Ig + Ig.T) + self.prior, th

    def predicted_p95(self, fit):
        info, th = self._global_info(fit)
        return self._p95(self._tre_mats(th), np.linalg.inv(info))

    def mark_failed(self, xy):
        self.failed.append((float(xy[0]), float(xy[1])))

    def _free(self):
        sp = self.c["min_spacing_mm"]
        return [cd for cd in self.cands if all(math.hypot(cd[0] - u[0], cd[1] - u[1]) >= sp for u in self.used)
                and all(math.hypot(cd[0] - u[0], cd[1] - u[1]) >= 50.0 for u in self.failed)]

    # ---------------------------------------------------------------- 選點
    def initial(self):
        """起始 start 點：粗估參數下，貪心讓資訊矩陣行列式最大（D-optimal）。"""
        info = self.prior.copy()
        for _ in range(self.c["start"]):
            best, bd = None, -np.inf
            for cd in self._free():
                d = np.linalg.slogdet(info + self._point_info(self.theta0, *cd))[1]
                if d > bd:
                    best, bd = cd, d
            if best is None:
                break
            info = info + self._point_info(self.theta0, *best)
            self.used.append(best)
        return [((x, y), c) for x, y, c in self.used]

    def next(self, fit):
        """下一點 ((x, y), c)；該停了回傳 None。"""
        Pinv, th = self._global_info(fit)
        M = self._tre_mats(th)
        now = self._p95(M, np.linalg.inv(Pinv))
        self.history.append(now)
        c = self.c
        if len(self.used) >= c["max_points"]:
            return None
        doubt = bool((fit.weights < c["suspicious_weight"]).any())   # 有可疑的點（壞點、滑很多）：先不停，多量幾點
        if len(self.used) >= c["min_points"] and not doubt:
            if now <= c["stop_p95"]:
                return None
            hs = self.history
            if len(hs) > c["patience"] and all(hs[-i - 2] - hs[-i - 1] < c["min_gain"] * hs[-i - 2] for i in range(c["patience"])):
                return None
        best, bv = None, np.inf
        for cd in self._free():
            v = self._p95(M, np.linalg.inv(Pinv + self._point_info(th, *cd)))
            if v < bv:
                best, bv = cd, v
        if best is None:
            return None
        self.used.append(best)
        return (best[0], best[1]), best[2]
