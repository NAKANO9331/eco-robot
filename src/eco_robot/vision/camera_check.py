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


GRID = [(fx, fy) for fy in (0.35, 0.55, 0.75) for fx in (0.3, 0.5, 0.7)]


def offset(ref_bgr, cur_bgr):
    """參考照片 → 現在畫面的偏移拆成 平移、轉動、縮放（調相機用）。對不起來回傳 None。
    dx, dy：畫面內容平均被移了幾像素（右、下為正）；rot：畫面內容順時針轉了幾度；scale：放大倍率；
    max：中間 3×3 個點最大偏移（和 check 用的同一個數）；ref_pts／cur_pts：那 9 個點在兩張圖上的位置（原尺寸）。"""
    H = homography(ref_bgr, cur_bgr)
    if H is None:
        return None
    h, w = ref_bgr.shape[:2]
    a = np.float32([[(w * fx, h * fy) for fx, fy in GRID]])
    b = cv2.perspectiveTransform(a, H)[0]
    a = a[0]
    d = b - a
    ca, cb = a.mean(0), b.mean(0)
    va, vb = a - ca, b - cb
    rot = float(np.degrees(np.arctan2((va[:, 0] * vb[:, 1] - va[:, 1] * vb[:, 0]).sum(), (va * vb).sum())))
    scale = float(np.linalg.norm(vb, axis=1).sum() / np.linalg.norm(va, axis=1).sum())
    return dict(dx=float(d[:, 0].mean()), dy=float(d[:, 1].mean()), rot=rot, scale=scale,
                max=float(np.linalg.norm(d, axis=1).max()), ref_pts=a, cur_pts=b, H=H)


def advice(o, lim=6.0):
    """offset() 的結果 → 要怎麼動相機（一行一個動作，最明顯的排前面）。
    相機往右轉，畫面內容往左移；往下壓，內容往上移；順時針轉，內容逆時針轉；往前靠近，內容變大。"""
    tips = []
    if abs(o["dx"]) >= 1.0:
        tips.append((abs(o["dx"]), f"相機鏡頭往{'右' if o['dx'] > 0 else '左'}轉一點（畫面要往{'左' if o['dx'] > 0 else '右'}移 {abs(o['dx']):.0f} px）"))
    if abs(o["dy"]) >= 1.0:
        tips.append((abs(o["dy"]), f"相機鏡頭往{'下' if o['dy'] > 0 else '上'}壓一點（畫面要往{'上' if o['dy'] > 0 else '下'}移 {abs(o['dy']):.0f} px）"))
    r_px = abs(o["rot"]) * np.pi / 180 * 300                       # 轉動造成畫面邊上大約幾像素
    if r_px >= 1.0:
        tips.append((r_px, f"相機{'順' if o['rot'] > 0 else '逆'}時針轉一點（畫面要{'逆' if o['rot'] > 0 else '順'}時針轉 {abs(o['rot']):.1f}°）"))
    s_px = abs(o["scale"] - 1) * 300
    if s_px >= 1.0:
        tips.append((s_px, f"相機往{'後退' if o['scale'] > 1 else '前靠'}一點（畫面{'大' if o['scale'] > 1 else '小'}了 {abs(o['scale'] - 1) * 100:.1f}%）"))
    tips = [t for _, t in sorted(tips, reverse=True)]
    state = "對準了" if o["max"] <= lim / 3 else ("可以用（在上限內）" if o["max"] <= lim else "偏太多，要調")
    return state, tips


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
