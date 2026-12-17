"""相機有沒有被碰動：拿現在的畫面和標定時存的參考照片比對。

2026-12-17 實機：相機被輕輕碰到，畫面偏了 20～35 像素（桌面上 1.5～2.5 cm），標定已經不準，
手臂照舊標定去撿，夾爪全部偏到積木旁邊。每次撿之前先比一次，偏太多就不撿。
比法：SIFT 特徵點配對，RANSAC 找出桌面的單應矩陣（積木、手和手臂的小變動會被當成離群點），
看畫面中間幾個點被移了多少像素。
"""
import cv2
import numpy as np

from eco_robot.paths import ROOT

DEFAULT_REF = "config/calibration/hand_eye_ref.png"
SCALE = 0.5                                             # 縮小一半再比，夠準也夠快


def ref_path(cfg):
    return ROOT / cfg.get("camera_check", {}).get("ref", DEFAULT_REF)


def save_reference(cfg, bgr):
    p = ref_path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", bgr)[1].tofile(str(p))
    return p


def load_reference(cfg):
    p = ref_path(cfg)
    if not p.exists():
        return None
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def _gray(bgr):
    g = bgr if bgr.ndim == 2 else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)


def _match(ref_bgr, cur_bgr, min_inliers=40):
    """縮小後的參考照片 → 現在畫面的單應矩陣（縮小尺寸），配對不夠回傳 None。"""
    a, b = _gray(ref_bgr), _gray(cur_bgr)
    sift = cv2.SIFT_create(4000)
    ka, da = sift.detectAndCompute(a, None)
    kb, db = sift.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < min_inliers or len(kb) < min_inliers:
        return None
    pairs = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [m[0] for m in pairs if len(m) == 2 and m[0].distance < 0.7 * m[1].distance]
    if len(good) < min_inliers:
        return None
    pa = np.float32([ka[m.queryIdx].pt for m in good])
    pb = np.float32([kb[m.trainIdx].pt for m in good])
    H, inl = cv2.findHomography(pa, pb, cv2.RANSAC, 2.0)
    if H is None or int(inl.sum()) < min_inliers:
        return None
    return H, a.shape


def homography(ref_bgr, cur_bgr):
    """參考照片像素 → 現在畫面像素（原尺寸）的單應矩陣；對不起來回傳 None。"""
    m = _match(ref_bgr, cur_bgr)
    if m is None:
        return None
    S = np.diag([SCALE, SCALE, 1.0])
    return np.linalg.inv(S) @ m[0] @ S


def shift_px(ref_bgr, cur_bgr):
    """參考照片 → 現在畫面：畫面中間 3×3 個點最多被移了幾像素（原尺寸）。配對不夠回傳 None。"""
    m = _match(ref_bgr, cur_bgr)
    if m is None:
        return None
    H, (h, w) = m
    grid = np.float32([[(w * fx, h * fy) for fx in (0.3, 0.5, 0.7) for fy in (0.35, 0.55, 0.75)]])
    moved = cv2.perspectiveTransform(grid, H)[0] - grid[0]
    return float(np.linalg.norm(moved, axis=1).max() / SCALE)


def check(cfg, bgr):
    """回傳 (沒問題, 偏移像素或 None, 說明)。沒有參考照片、或 camera_check.enabled 是 false 時不擋。"""
    c = cfg.get("camera_check", {})
    if not c.get("enabled", True):
        return True, None, ""
    ref = load_reference(cfg)
    if ref is None:
        return True, None, "沒有標定時的參考照片，不檢查相機有沒有被碰動（重新標定會存一張）"
    if float(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).mean()) < c.get("min_brightness", 40):   # 2026-12-16 實機：關燈後平均亮度 6
        return False, None, "畫面太暗（燈沒開？），看不清桌面，先不撿"
    if ref.shape != bgr.shape:
        return False, None, "現在的畫面和標定時的大小不一樣：相機設定變了，要重新標定"
    s = shift_px(ref, bgr)
    lim = c.get("max_shift_px", 6.0)
    if s is None:
        return False, None, "畫面和標定時的照片對不起來（相機可能被移動或擋住）：先檢查相機，必要時重新標定"
    if s > lim:
        return False, s, f"相機畫面比標定時偏了 {s:.0f} 像素（上限 {lim:.0f}）：相機被碰動了，要把相機放回原位或重新標定"
    return True, s, ""
