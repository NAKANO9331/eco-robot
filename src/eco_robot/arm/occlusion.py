"""手臂停在某個姿勢時，會不會在相機畫面上擋住要看的積木。

2026-12-20 使用者要求：分揀過程不要每次回停靠點，「放到不會擋住目標積木的地方就可以」。
做法：把手臂看成一條有粗細的折線（肩膀 → 手腕 → 指尖），每個點沿相機視線投到積木頂面高度的平面上；
投影點離某個要看的位置（還沒撿的積木、剛放的格子）太近，就算擋住。
相機中心＝手眼標定的 t（手臂 = R·相機 + t，相機原點在手臂座標的位置）。
"""
import math

SHOULDER = (0.0, 0.0, 190.0)       # 手臂座標：肩膀大約高度（mm）；比真的低一點，算起來比較保守
WRIST_UP = 60.0                    # 手腕（夾爪馬達盒）在指尖上方多高


def _project(p, cam, z_plane):
    """手臂上的點 p 沿相機視線投到 z = z_plane 的平面 → (x, y, 放大倍率)。p 比相機高或太接近就回傳 None。"""
    cz = cam[2]
    if cz - p[2] < 1.0:
        return None
    s = (cz - z_plane) / (cz - p[2])
    return cam[0] + (p[0] - cam[0]) * s, cam[1] + (p[1] - cam[1]) * s, s


def arm_points(pose, n=12):
    """手臂在 pose（指尖 x, y, z）時，沿肩膀 → 手腕 → 指尖取點。"""
    x, y, z = pose
    wrist = (x, y, z + WRIST_UP)
    pts = []
    for a, b in ((SHOULDER, wrist), (wrist, (x, y, z))):
        for i in range(n + 1):
            t = i / n
            pts.append(tuple(a[k] + (b[k] - a[k]) * t for k in range(3)))
    return pts


def blocks(pose, watch, cam, z_plane, arm_r=30.0, block_r=20.0):
    """pose 時手臂擋住 watch 裡哪些位置（回傳被擋的 (x, y) 清單）。"""
    hit = []
    proj = [q for q in (_project(p, cam, z_plane) for p in arm_points(pose)) if q is not None]
    for w in watch:
        if any(math.dist((px, py), w[:2]) < arm_r * s + block_r for px, py, s in proj):
            hit.append(tuple(w[:2]))
    return hit
