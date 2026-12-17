"""
固定視角相機的 3D 定位模組（模擬與真實相機共用）
================================================
讓機器人從一台固定的 RGB-D 相機（eye-to-hand）知道物體在真實世界（機器人基座座標）
的三維位置。流程與實機完全相同：

    1. 內參 K          ：模擬由 FOV 計算；RealSense 由 SDK 讀出出廠內參
    2. 外參 T_world_cam：OpenCV ArUco 標記 + solvePnP 標定（開源：OpenCV aruco 模組）
    3. 深度 → 3D 點    ：針孔模型反投影（與 librealsense rs2_deproject_pixel_to_point 相同）
    4. 桌面平面        ：RANSAC 擬合，以「離桌面高度」取代 z，抵消外參的微小傾斜
    5. 物體位置        ：分割遮罩內的點雲 → 中心、尺寸、朝向（最小外接矩形）、高度

座標慣例：相機座標採 OpenCV（x 右、y 下、z 前），世界座標 = 機器人基座座標（m）。
"""
import json
import math

import cv2
import numpy as np


# ======================================================================= 相機模型
class Camera:
    """針孔相機：內參 K、外參 T_world_cam（4x4，相機 → 世界）。"""

    def __init__(self, K, width, height, T_world_cam=None, dist=None):
        self.K = np.asarray(K, float)
        self.width, self.height = int(width), int(height)
        self.dist = np.zeros(5) if dist is None else np.asarray(dist, float)
        self.T_world_cam = np.eye(4) if T_world_cam is None else np.asarray(T_world_cam, float)
        vv, uu = np.mgrid[0:self.height, 0:self.width]
        self._uu, self._vv = uu.ravel(), vv.ravel()

    @classmethod
    def from_fov(cls, width, height, vfov_deg, **kw):
        """與 PyBullet computeProjectionMatrixFOV（垂直 FOV）一致的內參。"""
        f = (height / 2) / math.tan(math.radians(vfov_deg) / 2)
        K = [[f, 0, width / 2 - 0.5], [0, f, height / 2 - 0.5], [0, 0, 1]]
        return cls(K, width, height, **kw)

    # ---------------------------------------------------------------- 存取
    def to_dict(self):
        return dict(width=self.width, height=self.height, K=self.K.tolist(),
                    dist=self.dist.tolist(), T_world_cam=self.T_world_cam.tolist())

    @classmethod
    def from_dict(cls, d):
        return cls(d["K"], d["width"], d["height"], d.get("T_world_cam"), d.get("dist"))

    def save(self, path, **extra):
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({**self.to_dict(), **extra}, fh, indent=1, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    # ---------------------------------------------------------------- 投影
    @property
    def position(self):
        return self.T_world_cam[:3, 3]

    def deproject(self, us, vs, z):
        """像素 (u,v) + 深度 z（m，沿光軸）→ 相機座標點 (N,3)。"""
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        z = np.asarray(z, float)
        return np.stack([(us - cx) * z / fx, (vs - cy) * z / fy, z], -1)

    def to_world(self, pts_cam):
        R, t = self.T_world_cam[:3, :3], self.T_world_cam[:3, 3]
        return pts_cam @ R.T + t

    def world_map(self, depth_m):
        """整張深度圖 → (H, W, 3) 世界座標；深度無效 (<=0) 的像素為 NaN。"""
        z = depth_m.ravel()
        pts = self.to_world(self.deproject(self._uu, self._vv, z))
        pts[~(z > 0)] = np.nan
        return pts.reshape(self.height, self.width, 3)

    def project(self, pts_world):
        """世界座標點 → 像素 (N,2)。"""
        T = np.linalg.inv(self.T_world_cam)
        pc = pts_world @ T[:3, :3].T + T[:3, 3]
        uv = pc[:, :2] / pc[:, 2:3]
        return uv * (self.K[0, 0], self.K[1, 1]) + (self.K[0, 2], self.K[1, 2])


def opengl_view_to_T_world_cam(view_matrix):
    """PyBullet / OpenGL 視圖矩陣（column-major 16 值）→ OpenCV 慣例的 T_world_cam。"""
    V = np.array(view_matrix, float).reshape(4, 4).T          # 世界 → GL 相機
    T_cv_cam_world = np.diag([1.0, -1.0, -1.0, 1.0]) @ V       # GL(y上,z後) → CV(y下,z前)
    return np.linalg.inv(T_cv_cam_world)


def depth_buffer_to_meters(buf, near, far):
    """OpenGL 深度緩衝 [0,1] → 沿光軸距離 (m)。"""
    return far * near / (far - (far - near) * buf)


def pose_error(T_est, T_ref):
    """兩個位姿的位置誤差 (m) 與旋轉誤差 (deg)。"""
    dt = np.linalg.norm(T_est[:3, 3] - T_ref[:3, 3])
    R = T_est[:3, :3].T @ T_ref[:3, :3]
    ang = math.degrees(math.acos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    return float(dt), float(ang)


# ======================================================================= ArUco 外參標定
ARUCO_DICT = "DICT_4X4_50"


def aruco_dictionary(name=ARUCO_DICT):
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def make_marker_image(marker_id, px=400, border_ratio=0.25, name=ARUCO_DICT):
    """產生單一標記影像（含白邊）。標記黑框邊長 = px，總邊長 = px*(1+2*border_ratio)。"""
    m = cv2.aruco.generateImageMarker(aruco_dictionary(name), int(marker_id), px)
    b = int(px * border_ratio)
    return cv2.copyMakeBorder(m, b, b, b, b, cv2.BORDER_CONSTANT, value=255)


def _diag_center(c):
    """四角點 → 對角線交點（透視投影下的真正中心，比四點平均準）。"""
    p1, p2, p3, p4 = c
    d1, d2 = p3 - p1, p4 - p2
    A = np.array([d1, -d2]).T
    try:
        s = np.linalg.solve(A, p2 - p1)[0]
    except np.linalg.LinAlgError:
        return c.mean(0)
    return p1 + s * d1


def detect_markers(gray, name=ARUCO_DICT):
    """回傳 {id: 影像中心 (u,v)}（中心取兩條對角線的交點）。"""
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(aruco_dictionary(name), params)
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None:
        return {}
    return {int(i): _diag_center(c.reshape(4, 2).astype(float)) for i, c in zip(ids.ravel(), corners)}


def calibrate_extrinsics(gray, camera, marker_world, name=ARUCO_DICT):
    """以已知世界座標的標記中心解 PnP，求相機外參。
    marker_world : {id: (x, y, z)} 標記中心在機器人基座座標的位置 (m)
    回傳 (T_world_cam, info)；info 含偵測到的 id 與重投影誤差 (px)。"""
    found = detect_markers(gray, name)
    ids = [i for i in sorted(found) if i in marker_world]
    if len(ids) < 4:
        raise RuntimeError(f"只偵測到 {len(ids)} 個已知標記（需要 ≥ 4）：{sorted(found)}")
    obj = np.array([marker_world[i] for i in ids], np.float64)
    img = np.array([found[i] for i in ids], np.float64)
    # 多種解法都試，取重投影誤差最小者（共平面時 IPPE 偶爾會給錯解，SQPnP 較穩）
    best = None
    for flag in (cv2.SOLVEPNP_SQPNP, cv2.SOLVEPNP_ITERATIVE, cv2.SOLVEPNP_IPPE):
        try:
            n, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, img, camera.K, camera.dist, flags=flag)
        except cv2.error:
            continue
        for r, t, e in zip(rvecs, tvecs, np.ravel(errs)):
            if np.isfinite(e) and (best is None or e < best[0]):
                best = (float(e), r, t)
    if best is None:
        raise RuntimeError("solvePnP 失敗")
    _, rvec, tvec = best
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, camera.K, camera.dist, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, camera.K, camera.dist)
    rms = float(np.sqrt(((proj.reshape(-1, 2) - img) ** 2).sum(1).mean()))
    T_cam_world = np.eye(4)
    T_cam_world[:3, :3] = cv2.Rodrigues(rvec)[0]
    T_cam_world[:3, 3] = tvec.ravel()
    return np.linalg.inv(T_cam_world), dict(ids=ids, reproj_px=rms)


# ======================================================================= 桌面平面
def fit_plane_ransac(pts, iters=300, thresh=0.004, seed=0):
    """RANSAC 平面擬合。回傳 (n, d)：n·p + d = 0，n 朝上 (n_z > 0)。"""
    pts = pts[np.isfinite(pts).all(1)]
    if len(pts) > 20000:
        pts = pts[np.random.default_rng(seed).choice(len(pts), 20000, replace=False)]
    rng = np.random.default_rng(seed)
    best, best_n = None, -1
    for _ in range(iters):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        cnt = int((np.abs((pts - a) @ n) < thresh).sum())
        if cnt > best_n:
            best_n, best = cnt, (n, a)
    n, a = best
    inl = pts[np.abs((pts - a) @ n) < thresh]
    c = inl.mean(0)                                    # 以內點做最小平方精修
    n = np.linalg.svd(inl - c)[2][-1]
    if n[2] < 0:
        n = -n
    return n, float(-n @ c)


def height_above(plane, pts):
    n, d = plane
    return pts @ n + d


# ======================================================================= 物體位置
def object_pose(pts_world, heights=None):
    """物體點雲（可見部分）→ 位置描述。
    回傳 dict：center (x,y,z) 底面中心投影 + 半高、size (長,寬,高)、yaw (rad)、top_z。"""
    pts = pts_world[np.isfinite(pts_world).all(1)]
    h = pts[:, 2] if heights is None else heights[np.isfinite(pts_world).all(1)]
    rect = cv2.minAreaRect((pts[:, :2] * 1000).astype(np.float32))   # mm 精度
    (cx, cy), (w, l), ang = rect
    if w < l:
        w, l, ang = l, w, ang + 90
    top = float(np.percentile(h, 95))
    return dict(center=(cx / 1000, cy / 1000, top / 2), size=(w / 1000, l / 1000, top),
                yaw=math.radians(ang) % math.pi, top_z=top, n_points=int(len(pts)))


def format_pose(label, pose):
    x, y, z = pose["center"]
    L, W, H = pose["size"]
    return (f"{label:16s} x={x:+.3f} y={y:+.3f} z={z:+.3f} m  "
            f"尺寸 {L*100:.1f}×{W*100:.1f}×{H*100:.1f} cm  朝向 {math.degrees(pose['yaw']):5.1f}°")


def mask_from_polygon(poly, shape):
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
    return m.astype(bool)


def largest_component(mask, min_size=10):
    """遮罩中最大的 8-連通區域（像素座標 (N,2) row,col），無則 None。"""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[k, cv2.CC_STAT_AREA] < min_size:
        return None
    return np.argwhere(lab == k)
