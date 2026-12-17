"""
桌面平面：直接從深度找出桌面，不靠座標紙、也不靠設定檔裡的固定高度
=====================================================================
物體「高出桌面多少」用每個點到這個平面的距離算，桌面有點斜、相機深度有點偏都不影響。

    plane = fit_plane(pts)               # pts：(N, 3) mm；回傳 (n, d)，n·p + d = 0，|n| = 1
    h = height(plane, pts)               # 每個點在平面上方的距離（mm）
"""
import numpy as np


def fit_plane(pts, tol=4.0, iters=300, max_slope=None, up=None, min_frac=0.3, max_pts=20000, seed=0):
    """RANSAC 找點最多的平面。up：平面法向量要朝的方向（例如手臂座標的 +z，或朝相機）；
    max_slope：法向量和 up 的夾角上限（度），避免把牆面、積木側面當成桌面。找不到回 None。"""
    p = np.asarray(pts, float).reshape(-1, 3)
    p = p[np.isfinite(p).all(1)]
    if len(p) < 100:
        return None
    rng = np.random.default_rng(seed)
    if len(p) > max_pts:
        p = p[rng.choice(len(p), max_pts, replace=False)]
    up = None if up is None else np.asarray(up, float) / np.linalg.norm(up)
    cos_max = None if max_slope is None or up is None else np.cos(np.radians(max_slope))
    best, best_n = None, 0
    for _ in range(iters):
        a, b, c = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        if up is not None and n @ up < 0:
            n = -n
        if cos_max is not None and n @ up < cos_max:
            continue
        k = int((np.abs(p @ n - n @ a) < tol).sum())
        if k > best_n:
            best, best_n = (n, -n @ a), k
    if best is None or best_n < min_frac * len(p):
        return None
    n, d = best
    inl = p[np.abs(p @ n + d) < tol]                       # 用所有內點重新擬合（最小平方）
    c = inl.mean(0)
    n = np.linalg.svd(inl - c)[2][-1]
    if (up is not None and n @ up < 0) or (up is None and n @ best[0] < 0):
        n = -n
    return n, float(-n @ c)


def height(plane, pts):
    n, d = plane
    return np.asarray(pts, float) @ n + d


def cast(plane, rays, h, origin=None):
    """射線（origin + s × ray）打到「離桌面 h mm」那一層的點；plane、rays、origin 同一座標系。
    積木位置用「彩色遮罩的像素」沿射線投到已知高度，不用頂面的深度點：
    D405 在 40 cm 外的頂面深度雜訊有 ±5 mm，深度點的中心會偏 3～5 mm；
    彩色邊緣是像素級的（2026-12-15 實機 9 點：殘差中位數 3.6 → 1.4 mm）。"""
    n, d = plane
    rays = np.atleast_2d(np.asarray(rays, float))
    o = np.zeros(3) if origin is None else np.asarray(origin, float)
    s = (h - (o @ n + d)) / (rays @ n)
    return o + s[:, None] * rays


def flat(z):
    """水平桌面 z = 常數（手臂座標）：找不到平面時的退路。"""
    return np.array([0.0, 0.0, 1.0]), -float(z)


def fit_table_arm(P, z_hint, band=40.0, r=(80.0, 350.0), tol=4.0, step=3):
    """手臂座標的點雲 P (H, W, 3) → 桌面平面。只用離底座 r 範圍內、高度在 z_hint ± band 的點
    （排除手臂底座、遠處的地板或牆）；平面要接近水平（斜度 < 12°）。"""
    q = P[::step, ::step].reshape(-1, 3)
    q = q[np.isfinite(q).all(1)]
    rr = np.hypot(q[:, 0], q[:, 1])
    q = q[(rr > r[0]) & (rr < r[1]) & (np.abs(q[:, 2] - z_hint) < band)]
    return fit_plane(q, tol=tol, up=(0, 0, 1), max_slope=12.0)


def side_bias(plane, intr, center, edge, h, size, R=None, t=None, ss=4):
    """積木側面造成的中心偏差（3D，和 plane 同座標系）：整塊積木（頂面＋側面）在畫面上的輪廓
    投到頂面高度 h 再取平均，減掉真正的頂面中心。相機不在正上方時看得到側面，彩色遮罩包含側面，
    平均會被拉向遠離相機正下方的那一側，畫面邊緣可達 5～9 mm（2026-12-16 三次標定離線比較：
    跨次誤差 4.7 → 2.7 mm）。純幾何、沒有可調參數。
    center：頂面中心；edge：積木一個邊的方向（桌面上的單位向量）；size：邊長 mm。
    R、t：相機 → 這個座標系（p = R @ cam + t），plane 在相機座標時不用給。鏡頭照針孔算。"""
    import cv2
    n, _ = plane
    R = np.eye(3) if R is None else np.asarray(R, float)
    t = np.zeros(3) if t is None else np.asarray(t, float)
    e = np.asarray(edge, float); e = e - (e @ n) * n; e /= np.linalg.norm(e)
    f = np.cross(n, e)
    L = size / 2.0
    top = np.array([center + a * L * e + b * L * f for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))])
    P = np.vstack([top, top - h * n])
    C = (P - t) @ R                                        # → 相機座標
    uv = np.c_[intr.fx * C[:, 0] / C[:, 2] + intr.ppx, intr.fy * C[:, 1] / C[:, 2] + intr.ppy]
    x0, y0 = np.floor(uv.min(0)).astype(int) - 1
    x1, y1 = np.ceil(uv.max(0)).astype(int) + 2
    img = np.zeros(((y1 - y0) * ss, (x1 - x0) * ss), np.uint8)
    g = ((uv - [x0 - 0.5, y0 - 0.5]) * ss - 0.5) * 16
    cv2.fillConvexPoly(img, cv2.convexHull(np.round(g).astype(np.int32)), 1, lineType=cv2.LINE_8, shift=4)
    vv, uu = np.nonzero(img)
    u = x0 - 0.5 + (uu + 0.5) / ss
    v = y0 - 0.5 + (vv + 0.5) / ss
    rays = np.stack([(u - intr.ppx) / intr.fx, (v - intr.ppy) / intr.fy, np.ones(len(u))], 1) @ R.T
    return cast(plane, rays, h, origin=t).mean(0) - center


def side_corrected(plane, intr, pts, h, size, R=None, t=None, iters=2):
    """彩色遮罩投到頂面高度的點 pts (N, 3) → 扣掉側面偏差的頂面中心（見 side_bias）。
    邊的方向用這些點在桌面上的最小外接矩形。"""
    import cv2
    n, _ = plane
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = a - (a @ n) * n; e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
    pts = np.asarray(pts, float)
    m = pts.mean(0)
    (_, _), _, ang = cv2.minAreaRect(np.c_[pts @ e1, pts @ e2].astype(np.float32))
    edge = np.cos(np.radians(ang)) * e1 + np.sin(np.radians(ang)) * e2
    c = m
    for _ in range(iters):                                 # 偏差隨位置變化很慢，迭代兩次就夠
        c = m - side_bias(plane, intr, c, edge, h, size, R, t)
    return c
