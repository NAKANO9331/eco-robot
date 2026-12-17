"""
俯視平行夾爪抓取規劃（由舊版模擬專案移植，改為與相機／機器人無關）
輸入：物體點雲 (x, y, 離桌面高度)，以及周圍其他物體的 xy 點（避撞）。
"""
import math

import numpy as np

GRIPPER_MAX = 0.07        # 可夾最大寬度 (m)，依實際夾爪修改（Panda 張開 0.08）
FINGER_HALF = 0.016       # 手指半寬 (m)
FINGER_REACH = 0.058      # 手指外緣到夾取中心 (m)


def nearest_dist(a, b, max_b=3000):
    """a 中每個點到點集 b 的最近距離。"""
    if len(b) > max_b:
        b = b[np.linspace(0, len(b) - 1, max_b).astype(int)]
    return np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1).min(1))


def split_others(obj_xy, high_xy, margin=0.006):
    """高於桌面的點中，不屬於此物體（離物體點雲 > margin）的點 = 障礙物。"""
    lo, hi = obj_xy.min(0) - 0.08, obj_xy.max(0) + 0.08
    near = high_xy[np.all((high_xy > lo) & (high_xy < hi), axis=1)]
    if not len(near):
        return near
    return near[nearest_dist(near, obj_xy) > margin]


def plan_grasp(obj_pts, other_xy, gripper_max=GRIPPER_MAX, n_angles=12, max_centers=80,
               max_pts=800, center_xy=None):
    """obj_pts : (N,3) = (x, y, 離桌面高度)；other_xy : (M,2) 障礙物點。
    對每個閉合方向與候選中心，取手指帶 (|b|<FINGER_HALF) 內的物體點，
    要求寬度 < gripper_max 且兩指落點不碰到其他物體；
    分數 = 離重心距離 + 0.3 × 夾取寬度，取最小者。
    center_xy：物體中心估計（斜視時用頂面中心較準）；預設為點雲重心。
    回傳 dict(x, y, height, yaw, width) 或 None；yaw 為夾爪繞 z 軸角度（手指沿手掌 y 軸閉合）。"""
    rng = np.random.default_rng(0)
    if len(obj_pts) > max_pts:
        obj_pts = obj_pts[rng.choice(len(obj_pts), max_pts, replace=False)]
    if len(other_xy) > 3000:
        other_xy = other_xy[rng.choice(len(other_xy), 3000, replace=False)]
    xy, z = obj_pts[:, :2], obj_pts[:, 2]
    cen = xy.mean(0) if center_xy is None else np.asarray(center_xy, float)
    order = np.argsort(np.linalg.norm(xy - cen, axis=1))
    centers = xy[order[:: max(1, len(order) // max_centers)]]
    best = None
    for th in np.arange(n_angles) * math.pi / n_angles:
        d = np.array([math.cos(th), math.sin(th)])        # 閉合方向
        n = np.array([-d[1], d[0]])
        rel = xy[None, :, :] - centers[:, None, :]
        a, b = rel @ d, rel @ n
        strip = np.abs(b) < FINGER_HALF
        lo = np.where(strip, a, np.inf).min(1)
        hi = np.where(strip, a, -np.inf).max(1)
        width = hi - lo
        for ci in np.nonzero(width < gripper_max)[0]:
            g = centers[ci] + d * (lo[ci] + hi[ci]) / 2
            if len(other_xy):
                r2 = other_xy - g
                if np.any((np.abs(r2 @ n) < FINGER_HALF) & (np.abs(r2 @ d) < FINGER_REACH)):
                    continue
            score = np.linalg.norm(g - cen) + 0.3 * width[ci]
            if best is None or score < best[0]:
                best = (score, g, float(np.percentile(z[strip[ci]], 90)), th, float(width[ci]))
    if best is None:
        return None
    _, g, ztop, th, w = best
    gz = max(0.012, ztop - min(0.03, 0.5 * ztop))         # 夾在頂部往下一點
    yaw = (th + math.pi / 2 + math.pi / 2) % math.pi - math.pi / 2
    return dict(x=float(g[0]), y=float(g[1]), height=gz, yaw=yaw, width=w)


# ---------------------------------------------------------------- 吸盤（舊專案手臂的末端是吸盤）
SUCTION_RADIUS = 0.008    # 吸盤接觸半徑 (m)
FLAT_STD = 0.0025         # 接觸面高度標準差上限 (m)
FLAT_RANGE = 0.007        # 接觸面高低差上限 (m)


def plan_suction(obj_pts, center_xy=None, radius=SUCTION_RADIUS, max_candidates=200):
    """俯視吸取點：在物體頂部找一塊夠平的區域，越靠近物體中心越好。
    obj_pts : (N,3) = (x, y, 離桌面高度)。
    回傳 dict(x, y, height, flat)；flat=False 表示找不到平面，只能退而求其次吸頂點。"""
    if len(obj_pts) < 10:
        return None
    xy, h = obj_pts[:, :2], obj_pts[:, 2]
    top = float(np.percentile(h, 95))
    cen = xy.mean(0) if center_xy is None else np.asarray(center_xy, float)
    band = np.nonzero(h >= top - max(0.012, 0.25 * top))[0]   # 只看頂部
    order = band[np.argsort(np.linalg.norm(xy[band] - cen, axis=1))][:max_candidates]
    for i in order:
        near = np.linalg.norm(xy - xy[i], axis=1) < radius
        hs = h[near]
        if near.sum() >= 12 and hs.std() < FLAT_STD and np.ptp(hs) < FLAT_RANGE:
            c = xy[near].mean(0)
            return dict(x=float(c[0]), y=float(c[1]), height=float(np.median(hs)), flat=True)
    i = order[0]
    return dict(x=float(xy[i, 0]), y=float(xy[i, 1]), height=float(h[i]), flat=False)
