"""動態校準：相機、墊子、手臂任何一個被碰動，不必重新標定，用畫面自動修正。

2026-12-20 使用者要求：「攝像機可能牽動手臂移動，所以動態校準包括手臂、墊子和攝像機」。
標定正確的當下（手臂在停靠點）存一張參考 RGB-D 照片（save_reference）。之後拍照時：
  - 墊子：參考照片裡桌面高度、在撿取區內的點（墊子格線上的 SIFT 特徵，兩千多個）
  - 手臂：手臂停在停靠點時，參考照片裡高出桌面的手臂本體（橘色連桿、馬達盒、底座；五百多個）
兩組各自配對到現在的畫面，用深度把點升到 3D（相機座標 mm），RANSAC 找剛體變換
  T_mat、T_arm：參考時的相機座標 → 現在的相機座標。
沒動時兩者都是單位變換（2026-12-20 實測：墊子 0.1～0.5 mm、0.02～0.06°；手臂 0.26 mm、0.02°）。

修正（手臂(mm) = R·相機 + t）：
  - 手眼標定跟著手臂：R' = R·Ra⁻¹，t' = t − R·Ra⁻¹·ta（相機動了或手臂動了都一樣：手臂在相機裡的位置變了）
  - 墊子上的東西（撿取區、放置格）在手臂座標裡：x' = 標定'(T_mat(標定⁻¹(x)))
    相機動了 → 墊子和手臂一起動 → 這個變換是單位變換，格子不用動；只有墊子動了 → 格子跟著搬。
手臂只有在停靠點時才量得到（姿勢要和參考一樣）；其他姿勢只量墊子，墊子動了就回停靠點量一次手臂。
"""
import json
import math
import time

import cv2
import numpy as np

from eco_robot.paths import OUT, ROOT

REF = "config/calibration/dynamic_ref.npz"
DEFAULTS = dict(min_inliers_mat=200, min_inliers_arm=80, inlier_mm=2.0,
                still_mm=1.0, still_deg=0.15,          # 小於這個當作沒動（量測雜訊 0.1～0.5 mm）
                recheck_mm=2.0, recheck_deg=0.3,       # 墊子和上次採用的差超過這個才回停靠點重量手臂
                                                       # （2026-12-20 實機：手臂在格子上方擋住部分墊子，雜訊到 0.15° 就多跑一趟停靠點）
                max_mm=30.0, max_deg=5.0)              # 大於這個不自動修，要重新標定


def settings(cfg):
    return dict(DEFAULTS, **cfg.get("dynamic_calib", {}))


# ---------------------------------------------------------------- 幾何
def lift(pts, depth_m, intr):
    """像素 → 相機座標 mm（3×3 中位數深度）；沒深度的回傳 NaN。"""
    out = np.full((len(pts), 3), np.nan)
    h, w = depth_m.shape
    for i, (u, v) in enumerate(pts):
        x, y = int(round(u)), int(round(v))
        win = depth_m[max(y - 1, 0):min(y + 2, h), max(x - 1, 0):min(x + 2, w)]
        win = win[np.isfinite(win) & (win > 0)]
        if win.size:
            z = float(np.median(win)) * 1000.0
            out[i] = ((u - intr.ppx) / intr.fx * z, (v - intr.ppy) / intr.fy * z, z)
    return out


def kabsch(A, B):
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def ransac_rigid(A, B, thr=2.0, iters=400, seed=0):
    """A → B 的剛體變換 (R, t, 內點遮罩)。點不夠回傳 None。"""
    if len(A) < 6:
        return None
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        i = rng.choice(len(A), 3, replace=False)
        R, t = kabsch(A[i], B[i])
        inl = np.linalg.norm(A @ R.T + t - B, axis=1) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    if best.sum() < 6:
        return None
    for _ in range(2):                                   # 用內點重算，再收一次內點
        R, t = kabsch(A[best], B[best])
        best = np.linalg.norm(A @ R.T + t - B, axis=1) < thr
    return R, t, best


def size(R, t):
    """變換大小：(平移 mm, 轉角 °)。"""
    return float(np.linalg.norm(t)), float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


# ---------------------------------------------------------------- 參考照片
def _inside(x, y, poly):
    """點 (x, y)（陣列）在多邊形內（射線法，向量化）。"""
    poly = np.asarray(poly, float)
    res = np.zeros(np.shape(x), bool)
    n = len(poly)
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        with np.errstate(divide="ignore", invalid="ignore"):
            cross = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1)
        res ^= cross
    return res


def masks(depth_m, intr, calib, cfg):
    """參考照片的兩個遮罩（uint8 0/255）：
    墊子＝桌面高度（±4 mm）、在撿取區多邊形內；手臂＝高出桌面 15 mm 以上、靠近底座（r < 110）或高 45 mm 以上、
    x < 260（排除靠相機的三腳架）——停靠點的手臂本體；撿取區的積木（高 25 mm、r ≥ 140）不算。"""
    R, t = calib
    P = intr.cloud_mm(depth_m) @ R.T + t
    ok = np.isfinite(P).all(-1)
    X, Y = np.where(ok, P[..., 0], 1e9), np.where(ok, P[..., 1], 1e9)
    h = np.where(ok, P[..., 2] - cfg["z_table"], -1e9)
    mat = ok & (np.abs(h) < 4.0) & _inside(X, Y, cfg["pick_area"]["polygon"])
    arm = ok & (h > 15.0) & ((np.hypot(X, Y) < 110.0) | (h > 45.0)) & (X < 260.0)
    k = np.ones((5, 5), np.uint8)
    return (cv2.morphologyEx(mat.astype(np.uint8), cv2.MORPH_OPEN, k) * 255,
            cv2.morphologyEx(arm.astype(np.uint8), cv2.MORPH_OPEN, k) * 255)


def save_reference(cfg, color, depth_m, intr, calib, path=None):
    """標定正確、手臂在停靠點時存參考：彩色、深度、兩個遮罩、當下的標定。"""
    mat, arm = masks(depth_m, intr, calib, cfg)
    p = ROOT / (path or cfg.get("dynamic_calib", {}).get("ref", REF))
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, color=color, depth=depth_m, mat=mat, arm=arm, R=calib[0], t=calib[1],
                        intr=np.array([intr.fx, intr.fy, intr.ppx, intr.ppy]), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    return p, int((mat > 0).sum()), int((arm > 0).sum())


def capture_reference(cfg, park=True, port=None):
    """手臂回停靠點（park=True 時手臂會動）→ 拍 5 張平均 → 存成新的動態校準參考（舊的備份）。
    重新標定（self_calib）寫入新標定後自動呼叫；也可單獨用 scripts/calibration/handeye/dynamic_ref.py。"""
    import shutil

    from eco_robot.vision import handeye
    if park:
        from eco_robot.arm.wlkata import WlkataArm
        arm = WlkataArm(cfg, port) if port else WlkataArm(cfg)
        try:
            if "Alarm" in str(arm.arm.get_state()):
                arm.home()
            arm.park()
        finally:
            arm.close()
    src = handeye.open_source(None, cfg)
    try:
        time.sleep(0.5)
        color, depth = src.read_avg(5)
        intr = src.intr
    finally:
        src.stop()
    old = ROOT / cfg.get("dynamic_calib", {}).get("ref", REF)
    if old.exists():
        shutil.copy(old, old.with_name(f"{old.stem}.before_{time.strftime('%Y%m%d_%H%M%S')}{old.suffix}"))
    p, nm, na = save_reference(cfg, color, depth, intr, handeye.load_calib(cfg["calib"]))
    print(f"動態校準參考照片 → {p}（墊子 {nm} 像素、手臂 {na} 像素）")
    if na < 20000:
        print("⚠ 手臂像素很少：手臂可能不在停靠點或被擋住，跑 dynamic_ref.py --park 重存")
    return p


def load_reference(cfg, path=None):
    p = ROOT / (path or cfg.get("dynamic_calib", {}).get("ref", REF))
    if not p.exists():
        return None
    d = np.load(p)
    return {k: d[k] for k in d.files}


# ---------------------------------------------------------------- 量測
_SIFT = None


def _sift():
    global _SIFT
    if _SIFT is None:
        _SIFT = cv2.SIFT_create(0, 3, 0.02)
    return _SIFT


def _gray(c):
    return c if c.ndim == 2 else cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)


def measure(ref, color, depth_m, intr, which, s=None, ref_kp=None):
    """which：'mat' 或 'arm'。→ dict(R, t, n, mm, deg) 或 dict(error=...)。
    參考照片的遮罩區找特徵，配對到現在畫面（遮罩外擴 40 px：東西移動後還在附近），深度升 3D，RANSAC。"""
    s = s or DEFAULTS
    sift = _sift()
    m = ref[which]
    if ref_kp is not None and which in ref_kp:
        k1, d1 = ref_kp[which]
    else:
        k1, d1 = sift.detectAndCompute(_gray(ref["color"]), m)
        if ref_kp is not None:
            ref_kp[which] = (k1, d1)
    k2, d2 = sift.detectAndCompute(_gray(color), cv2.dilate(m, np.ones((81, 81), np.uint8)))
    if d1 is None or d2 is None or len(k1) < 6 or len(k2) < 6:
        return dict(error="特徵太少", n=0)
    good = [a for a, b in (p for p in cv2.BFMatcher().knnMatch(d1, d2, k=2) if len(p) == 2) if a.distance < 0.75 * b.distance]
    rintr = ref["intr"]
    RI = type("I", (), dict(fx=rintr[0], fy=rintr[1], ppx=rintr[2], ppy=rintr[3]))
    A = lift([k1[g.queryIdx].pt for g in good], ref["depth"], RI)
    B = lift([k2[g.trainIdx].pt for g in good], depth_m, intr)
    ok = np.isfinite(A).all(1) & np.isfinite(B).all(1)
    r = ransac_rigid(A[ok], B[ok], s["inlier_mm"])
    need = s["min_inliers_" + which]
    if r is None or r[2].sum() < need:
        return dict(error=f"配對點不夠（{0 if r is None else int(r[2].sum())} < {need}）", n=0 if r is None else int(r[2].sum()))
    R, t, inl = r
    mm, deg = size(R, t)
    return dict(R=R, t=t, n=int(inl.sum()), mm=mm, deg=deg)


# ---------------------------------------------------------------- 修正
def corrected_calib(ref, T_arm):
    """手臂在相機裡動了 T_arm（參考相機座標 → 現在）→ 新的手眼標定 (R', t')。"""
    R0, t0 = ref["R"], ref["t"]
    Ra, ta = T_arm
    R1 = R0 @ Ra.T
    return R1, t0 - R1 @ ta


def region_map(ref, calib_new, T_mat):
    """參考時手臂座標的墊子上的點 → 現在手臂座標（2D 剛體：旋轉角 °、平移；墊子平放，只取平面部分）。
    回傳 f(x, y) → (x', y') 和 轉角（度）。"""
    R0, t0 = ref["R"], ref["t"]
    R1, t1 = calib_new
    Rm, tm = T_mat
    z = 0.0

    def f(x, y, z_=None):
        p = np.array([x, y, z if z_ is None else z_], float)
        cam0 = R0.T @ (p - t0)
        cam1 = Rm @ cam0 + tm
        q = R1 @ cam1 + t1
        return float(q[0]), float(q[1])
    a, b = f(0.0, 0.0), f(100.0, 0.0)
    ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    return f, ang


def apply_regions(cfg_ref, cfg, f, ang):
    """把參考時的撿取區、放置格、放置點、格線角度、放置補償，搬到墊子現在的位置（寫進 cfg，原地改）。"""
    zt = cfg_ref["z_table"]
    r1 = lambda p: [round(v, 1) for v in f(p[0], p[1], zt)]          # noqa: E731
    pa = cfg_ref["pick_area"]
    cfg["pick_area"] = dict(pa, polygon=[r1(p) for p in pa["polygon"]],
                            exclude=[[r1(p) for p in e] for e in pa.get("exclude", [])])
    cfg["drop_cells"] = {k: [r1(p) for p in v] for k, v in cfg_ref.get("drop_cells", {}).items()}
    cfg["drop_zones"] = {k: r1(v) + list(v[2:]) for k, v in cfg_ref.get("drop_zones", {}).items()}
    if cfg_ref.get("drop_yaw") is not None:
        cfg["drop_yaw"] = round(cfg_ref["drop_yaw"] + ang, 2)
    dc = cfg_ref.get("drop_correction")
    if dc:
        cfg["drop_correction"] = dict(dc, cells=[r1(e[:2]) + list(e[2:]) for e in dc.get("cells", [])])


def log(rec):
    try:
        OUT.mkdir(parents=True, exist_ok=True)
        with open(OUT / "dynamic_calib.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(rec, time=time.strftime("%Y-%m-%d %H:%M:%S")), ensure_ascii=False, default=float) + "\n")
    except OSError:
        pass
