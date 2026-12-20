"""
Hand-eye 相機偵測：D405 + 4 點手眼標定（E:/Hand-eye 專案）→ Mirobot 直角座標（mm）的物體位置
================================================================================================
和 Hand-eye/auto_pick_color.py 相同的做法：像素深度 → 相機 3D（mm）→ R @ p + t → 手臂座標，
取物體點雲「最高處往下 5 mm 內」的點的中位數當吸取點（盡量排除側面）。

偵測物體有三種：
  block  頂面貼回收物圖片的積木（eco_robot.vision.blocks）：深度找積木、和參考圖比對認圖片
  yolo   垃圾分類模型（model_zoo.py，own+edwin）：遮罩內的點 → 位置，類別是臺灣 7 類
  color  Hand-eye 的 HSV 顏色積木：紅綠藍 → config/handeye.json 的 color_classes 對應到垃圾類別（測試用）

輸出格式同 TrashLocator.locate：center / suction 為手臂座標（公尺），另有 robot_mm（mm）。

    python -m eco_robot.vision.handeye                      # 即時預覽（D405），按 q 離開、s 存一張到 captures_handeye/
    python -m eco_robot.vision.handeye --detector color     # 改看顏色積木
    python -m eco_robot.vision.handeye --source 資料夾       # 離線影像（save_frame 存的格式）
"""
import argparse
import dataclasses
import glob
import json
import math
import os
import time

import cv2
import numpy as np

from eco_robot.paths import OUT, ROOT
from eco_robot.vision import table

CFG_JSON = os.path.join(ROOT, "config", "handeye.json")
CLASS_ZH = {"paper": "紙類", "paper_container": "紙容器", "plastic": "塑膠類", "metal": "金屬類",
            "glass": "玻璃類", "general": "一般垃圾", "food_waste": "廚餘", "unknown": "看不出來的東西"}


def load_config(path=CFG_JSON):
    with open(path, encoding="utf-8") as fh:
        return {k: v for k, v in json.load(fh).items() if not k.startswith("說明")}


def load_calib(path):
    """hand_eye_calib.npz（scripts/calibration/handeye/self_calib.py 的輸出）：手臂(mm) = R @ 相機(mm) + t"""
    if not os.path.isabs(path):
        path = os.path.join(ROOT, path)
    if not os.path.exists(path):
        raise SystemExit(f"找不到手眼標定檔 {path}，請在 config/handeye.json 的 calib 設定路徑")
    d = np.load(path)
    return np.asarray(d["R"], float), np.asarray(d["t"], float)


# ============================================================ 相機
class Intrinsics:
    """針孔模型（可選鏡頭畸變）。D405 深度鏡頭畸變為 0；彩色鏡頭有（inverse Brown-Conrady，k1 -0.054、k2 0.057、k3 -0.019），
    但實測校正後標定沒有變好，相機目前照針孔用（見 D405）。
    coeffs＝RealSense 的 [k1, k2, p1, p2, k3]，像素 → 去畸變的正規化座標（同 rs2_deproject_pixel_to_point）。"""

    def __init__(self, width, height, fx, fy, ppx, ppy, coeffs=None):
        self.width, self.height = int(width), int(height)
        self.fx, self.fy, self.ppx, self.ppy = float(fx), float(fy), float(ppx), float(ppy)
        self.coeffs = [float(c) for c in coeffs] if coeffs is not None and any(coeffs) else None

    def to_dict(self):
        d = dict(width=self.width, height=self.height, fx=self.fx, fy=self.fy, ppx=self.ppx, ppy=self.ppy)
        if self.coeffs:
            d["coeffs"] = self.coeffs
        return d

    @classmethod
    def from_dict(cls, d):
        return cls(d["width"], d["height"], d["fx"], d["fy"], d["ppx"], d["ppy"], d.get("coeffs"))

    def normalize(self, u, v):
        """像素 → 去畸變後的正規化座標 (x, y)（z = 1 的射線）。"""
        x, y = (np.asarray(u, float) - self.ppx) / self.fx, (np.asarray(v, float) - self.ppy) / self.fy
        if self.coeffs:
            k1, k2, p1, p2, k3 = self.coeffs
            r2 = x * x + y * y
            f = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
            x, y = x * f + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), y * f + 2 * p2 * x * y + p1 * (r2 + 2 * y * y)
        return x, y

    def rays(self, mask):
        """遮罩裡每個像素的相機射線方向 (N, 3)（z = 1）。"""
        v, u = np.nonzero(mask)
        x, y = self.normalize(u, v)
        return np.stack([x, y, np.ones(len(u))], 1)

    def cloud_mm(self, depth_m):
        """深度圖（公尺，0 = 沒有深度）→ 每個像素的相機座標 (H, W, 3) mm；沒有深度的為 NaN。"""
        h, w = depth_m.shape
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        z = depth_m.astype(np.float64) * 1000.0
        z[(depth_m <= 0.1) | (depth_m >= 1.0)] = np.nan       # 同 Hand-eye：只用 10 cm～1 m
        x, y = self.normalize(u, v)
        return np.dstack([x * z, y * z, z])


class D405:
    """RealSense D405，640x480，深度對齊到彩色；read_avg 取多張深度的中位數（忽略 0）。"""

    def __init__(self, width=640, height=480, fps=30):
        import pyrealsense2 as rs
        self.rs = rs
        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        prof = self.pipe.start(cfg)
        self.align = rs.align(rs.stream.color)
        self.scale = prof.get_device().first_depth_sensor().get_depth_scale()
        i = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        # 彩色鏡頭有畸變係數，但 2026-12-16 用 12 點標定照片比較：校正後殘差沒有變小（2.30 → 2.45 mm），
        # 而且標定是用不校正的算出來的，兩邊要一致 → 照舊用針孔。Intrinsics 的 coeffs 留著，離線比較用。
        self.intr = Intrinsics(i.width, i.height, i.fx, i.fy, i.ppx, i.ppy)
        for _ in range(15):                                   # 等自動曝光穩定
            self.pipe.wait_for_frames()

    def read(self):
        while True:
            fs = self.align.process(self.pipe.wait_for_frames())
            d, c = fs.get_depth_frame(), fs.get_color_frame()
            if d and c:
                return np.asanyarray(c.get_data()).copy(), np.asanyarray(d.get_data()).astype(np.float32) * self.scale

    def read_avg(self, n=5):
        color, depths = None, []
        for _ in range(max(1, n)):
            color, d = self.read()
            depths.append(np.where(d > 0, d, np.nan))
        with np.errstate(all="ignore"):
            depth = np.nanmedian(np.stack(depths), axis=0)
        return color, np.nan_to_num(depth, nan=0.0).astype(np.float32)

    def stop(self):
        self.pipe.stop()


class FrameFolder:
    """離線來源：*.jpg + 同名 *_depth.png（mm，uint16）+ intrinsics.json。輪流讀。"""

    def __init__(self, folder):
        with open(os.path.join(folder, "intrinsics.json"), encoding="utf-8") as fh:
            self.intr = Intrinsics.from_dict(json.load(fh))
        self.files = sorted(glob.glob(os.path.join(folder, "*.jpg")))
        if not self.files:
            raise SystemExit(f"{folder} 中沒有 .jpg")
        self.i = 0

    def read(self):
        f = self.files[self.i % len(self.files)]
        self.i += 1
        color = cv2.imread(f)
        depth = cv2.imread(f[:-4] + "_depth.png", cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
        return color, depth

    def read_avg(self, n=1):
        return self.read()

    def stop(self):
        pass


def save_frame(folder, name, color, depth_m, intr):
    os.makedirs(folder, exist_ok=True)
    cv2.imwrite(os.path.join(folder, name + ".jpg"), color, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(os.path.join(folder, name + "_depth.png"), np.clip(depth_m * 1000, 0, 65535).astype(np.uint16))
    with open(os.path.join(folder, "intrinsics.json"), "w", encoding="utf-8") as fh:
        json.dump(intr.to_dict(), fh, indent=1)


def open_source(source=None, cfg=None):
    w, h = (cfg or {}).get("camera_size", [640, 480])
    return FrameFolder(source) if source else D405(w, h)


# ============================================================ 偵測
class ColorDetector:
    """Hand-eye 的 HSV 顏色積木。回傳和 model_zoo.Det 相同欄位的物件。
    顏色只是初篩：定位時還要通過形狀檢查（HandEyeLocator.not_block）才算積木。"""
    shape_check = True

    def __init__(self, cfg):
        self.ranges = {k: [(np.array(lo), np.array(hi)) for lo, hi in v] for k, v in cfg["hsv"].items()}
        self.classes = cfg["color_classes"]
        self.area = cfg.get("color_area", [250, 15000])

    def predict(self, bgr):
        from eco_robot.vision.model_zoo import Det
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        k = np.ones((5, 5), np.uint8)
        out = []
        for name, ranges in self.ranges.items():
            if name not in self.classes:
                continue
            mask = np.zeros(hsv.shape[:2], np.uint8)
            for lo, hi in ranges:
                mask |= cv2.inRange(hsv, lo, hi)
            mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
            n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
            for i in range(1, n):
                x, y, w, h, area = stats[i]
                if not self.area[0] <= area <= self.area[1]:
                    continue
                out.append(Det(cls=self.classes[name], conf=1.0, box=np.array([x, y, x + w, y + h], float),
                               mask=lab == i, source="color", raw=name))
        return out


class HandEyeLocator:
    """影像＋深度 → 手臂座標的物體清單。detector 有 predict(bgr) → [Det]。
    高度一律量到「從深度找出的桌面平面」（vision/table.py），不靠座標紙或固定的桌面高度；
    回報的 z ＝ 設定的手臂桌面高度 z_table ＋ 高出桌面的量。"""

    def __init__(self, detector, calib, cfg):
        self.det, (self.R, self.t), self.cfg = detector, calib, cfg
        self.area = cfg["pick_area"]
        self.block_h = cfg.get("block_height_mm") if getattr(detector, "classes", None) else None
        # 遮罩含看得到的側面（顏色積木、分割模型）→ 扣側面偏差；圖片積木的遮罩是拉正的頂面（top_only），不用扣
        self.block_size = None if getattr(detector, "top_only", False) else cfg.get("block_size_mm", 25.0)
        self.check = bool(self.block_h) and getattr(detector, "shape_check", False)   # 顏色積木：要像一塊積木才算
        self.plane, self.rejected, self.outside = None, [], []

    def to_robot(self, pts_cam_mm):
        return pts_cam_mm @ self.R.T + self.t

    @staticmethod
    def colored_top(px, sel, H, h_top, min_cover=0.5):
        """頂面大半有顏色才用彩色遮罩定中心；頂面是白的（只有側面有顏色）時遮罩只剩側邊，中心會偏向看得到的那一側，
        這時退回用頂面深度點。"""
        if px is None or not px.any():
            return False
        top = sel & (H >= h_top - 5.0)
        return top.sum() > 0 and (px & top).sum() >= min_cover * top.sum()

    def cast(self, intr, mask, h):
        """遮罩像素沿相機射線打到「離桌面 h mm」那一層 → 手臂座標 (N, 3)。比頂面深度點的中位數準（見 table.cast）。"""
        return table.cast(self.plane, intr.rays(mask) @ self.R.T, h, origin=self.t)

    def in_area(self, x, y, z):
        return in_area(self.area, x, y, z)

    def not_block(self, mask, top, h_top, H):
        """顏色積木的形狀檢查：回傳不像積木的原因，像就回傳空字串。
        綠色電源燈、背景的同色盒子、手臂上的顏色都會在這裡被擋掉。"""
        g = self.cfg.get("block_check", {})
        lo, hi = g.get("size_mm", [15.0, 40.0])
        n = max(1, round(h_top / self.block_h))
        tol = g.get("height_tol_mm", 7.0)
        dh = h_top - n * self.block_h
        if dh > tol or -dh > g.get("height_tol_low_mm", tol):        # 偏低可以多容許：黃色積木的深度量起來偏低
            return f"高出桌面 {h_top:.0f} mm，不是積木的高度"
        (_, _), (w, l), _ = cv2.minAreaRect(top[:, :2].astype(np.float32))
        if max(w, l) < lo:
            return f"太小（{max(w, l):.0f} mm），不是積木（可能是燈號或反光）"
        if max(w, l) > hi:
            return f"太大（{max(w, l):.0f} mm），不是一塊積木"
        m8 = mask.astype(np.uint8)
        ring = (cv2.dilate(m8, np.ones((31, 31), np.uint8)) > 0) & ~(cv2.dilate(m8, np.ones((9, 9), np.uint8)) > 0)
        hr = H[ring]
        hr = hr[np.isfinite(hr)]
        if len(hr) >= 20 and (np.abs(hr) < 6.0).mean() < g.get("min_table_ring", 0.25):
            return "周圍不是桌面，不是放在桌上的積木（可能是手臂或其他東西上的顏色）"
        return ""

    @staticmethod
    def raised(H, min_h, max_h):
        """高出桌面 min_h～max_h 的像素分成一塊一塊（連通區域）的標籤圖。
        max_h 以上（手臂、吸盤管線）不算，免得手臂伸過積木上方時和積木連成一塊。"""
        with np.errstate(invalid="ignore"):
            up = ((H > min_h) & (H < max_h)).astype(np.uint8)
        up = cv2.morphologyEx(up, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return cv2.connectedComponents(up)[1]

    @staticmethod
    def whole_object(mask, lab, others=None):
        """顏色只用來認「是哪一塊、什麼類別」：積木可能只有側面有顏色、頂面是白的，
        所以物體範圍改用和顏色區域重疊最多的那一塊「高出桌面的區域」（含頂面）。
        others：其他色塊的遮罩。兩塊不同色的積木靠在一起時高出桌面的區域會連成一塊
        （2026-12-17 實機：放置格裡紅、綠兩塊被量成 64 mm），只留離自己的顏色比離別的顏色近的部分。"""
        ids = lab[mask & (lab > 0)]
        if ids.size < 10:
            return mask
        region = lab == np.bincount(ids).argmax()
        if others is not None and (others & region).any():
            d_me = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)
            d_ot = cv2.distanceTransform((~others).astype(np.uint8), cv2.DIST_L2, 3)
            region = region & (d_me <= d_ot) & ~others
            region = region | mask
        return region

    def locate(self, color, depth_m, intr):
        P = self.to_robot(intr.cloud_mm(depth_m))                       # (H, W, 3) 手臂座標，沒有深度為 NaN
        zt, min_h = self.cfg["z_table"], self.cfg["min_height_mm"]
        self.plane = table.fit_table_arm(P, zt) or table.flat(zt)
        H = table.height(self.plane, P)                                 # 每個像素高出桌面多少（mm）
        if getattr(self.det, "uses_depth", False):
            self.det.plane = self.plane
            dets = self.det.predict(color, depth_m, intr)
        else:
            dets = self.det.predict(color)
        out, self.rejected, self.outside = [], [], []
        lab = self.raised(H, min_h, self.area["z"][1] - zt + 10.0) if self.check else None
        masks = [d.mask for d in dets]
        for i, d in enumerate(dets):
            px = d.mask                                                  # 偵測器原本的遮罩（彩色像素），定位中心用
            if lab is not None and d.mask is not None:
                rest = [m for j, m in enumerate(masks) if j != i and m is not None and dets[j].raw != d.raw]
                ot = np.logical_or.reduce(rest) if rest else None
                d = dataclasses.replace(d, mask=self.whole_object(d.mask, lab, ot))
            if d.mask is not None:
                m = cv2.erode(d.mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool)
            else:
                x1, y1, x2, y2 = (int(round(float(v))) for v in d.box)
                m = np.zeros(depth_m.shape, bool)
                m[max(0, y1):y2, max(0, x1):x2] = True
            sel = m & np.isfinite(H)
            pts, h = P[sel], H[sel]
            o = dict(cls=d.cls, zh=CLASS_ZH.get(d.cls, d.cls), conf=float(d.conf), source=d.source, raw=d.raw,
                     box=[float(v) for v in d.box], depth_ok=False, suction=None, robot_mm=None,
                     center=[float("nan")] * 3, note="")
            if len(pts) >= 10:
                keep = h > min_h * 0.5                                   # 只算高出桌面的部分（框裡的桌面不要）
                pr, hh = pts[keep], h[keep]
                if len(pr) >= 5:
                    h_top = float(np.percentile(hh, 80))                  # 同 Hand-eye：80 百分位當頂面，往下 5 mm 內
                    top = pr[hh >= h_top - 5.0]
                    if self.block_h:                                      # 積木：依層數鎖定頂面高度
                        z = zt + max(1, round(h_top / self.block_h)) * self.block_h
                    else:
                        z = zt + h_top
                    ctr = top                                             # 中心：彩色遮罩沿射線投到頂面高度（見 table.cast）
                    x, y = (float(v) for v in np.median(ctr[:, :2], axis=0))
                    if self.colored_top(px, sel, H, h_top):
                        ctr = self.cast(intr, px, z - zt)
                        x, y = (float(v) for v in np.median(ctr[:, :2], axis=0))
                        if self.block_size:                           # 扣掉側面偏差（見 table.side_bias）
                            x, y = (float(v) for v in table.side_corrected(
                                self.plane, intr, ctr, z - zt, self.block_size, R=self.R, t=self.t)[:2])
                    o.update(depth_ok=True, robot_mm=[round(x, 1), round(y, 1), round(z, 1)],
                             center=[x / 1000, y / 1000, (z + zt) / 2000], yaw_deg=top_yaw(ctr))
                    # 角度也用彩色投影：深度點在 ~400 mm 雜訊大，2026-12-15 實機深度算 15.9°、彩色 65.2°，
                    # 夾爪斜 45° 合上把積木推開；gripper.yaw0 也是用彩色投影量的，兩邊要同一種算法
                    why = self.not_block(d.mask if d.mask is not None else m, top, h_top, H) if self.check else ""
                    if why:
                        self.rejected.append(dict(o, note=why))
                        continue
                    if h_top < min_h:
                        o["note"] = "太扁，吸盤吸不到"
                    elif not self.in_area(x, y, z):
                        o["note"] = "不在撿取區"
                    else:
                        o["suction"] = dict(x=x / 1000, y=y / 1000, z=z / 1000, flat=True)
            if self.block_h and (not o["depth_ok"] or not self.in_area(*o["robot_mm"])):
                if o["depth_ok"]:
                    self.outside.append(o)        # 撿取區外的積木（例如已放進放置格的）：放置時用來判斷哪格滿了
                continue  # 積木只看撿取區裡的：已放進放置區的、背景雜物都不算，也不會算成「吸不到」
            if not o["depth_ok"]:
                o["note"] = "沒有深度（透明或太近）"
            out.append(o)
        return out


def in_area(a, x, y, z=None):
    """撿取區（手臂座標 mm）。可以是矩形（x、y 範圍），也可以是多邊形：
    polygon＝範圍外框（例如整張墊子），exclude＝裡面要扣掉的多邊形（放置用的格子區：已分類好的積木不再撿），
    reach＝離手臂底座的距離範圍（太遠夾不到）。z 給 None 就不檢查高度。"""
    if "x" in a and not a["x"][0] <= x <= a["x"][1]:
        return False
    if "y" in a and not a["y"][0] <= y <= a["y"][1]:
        return False
    if z is not None and "z" in a and not a["z"][0] <= z <= a["z"][1]:
        return False
    if "reach" in a and not a["reach"][0] <= math.hypot(x, y) <= a["reach"][1]:
        return False
    inside = lambda poly: cv2.pointPolygonTest(np.asarray(poly, np.float32), (float(x), float(y)), False) >= 0
    if "polygon" in a and not inside(a["polygon"]):
        return False
    return not any(inside(e) for e in a.get("exclude", []))


def top_yaw(top_mm, min_pts=15):
    """頂面的點（手臂座標 mm）→ 積木的邊和手臂 x 軸夾幾度（0～90，正方形每 90° 一樣）；點太少回傳 None。
    夾爪要轉到和積木的邊平行才夾得進去（張開 35 mm，積木 25 mm，斜 45° 時對角線也是 35 mm）。"""
    if len(top_mm) < min_pts:
        return None
    _, _, ang = cv2.minAreaRect(np.asarray(top_mm[:, :2], np.float32))
    return round(float(ang) % 90.0, 1)


def stable_objects(objs_a, objs_b, tol_mm=3.0):
    """連拍兩張各自定位：位置（手臂座標）兩張差不到 tol_mm 的才算數。
    拍照時有人的手、還在晃的東西會被剔除（2026-12-15 實機：放積木的手還在畫面裡，積木位置偏了 9 mm）。
    兩張都有把握（≥ 0.5）卻類別不同的，信心壓到 0.49（不撿）；第一張沒把握、第二張有把握的，用第二張。回傳 (穩定的物體, 是否全部穩定)；沒有位置的物體照第一張保留。"""
    out, all_ok = [], len(objs_a) == len(objs_b)
    for o in objs_a:
        p = o.get("robot_mm")
        if not p:
            out.append(o)
            continue
        same = [q for q in objs_b if q.get("robot_mm") and math.dist(p[:2], q["robot_mm"][:2]) < tol_mm]
        if same:
            if o.get("conf", 0) < 0.5:
                sure = [q for q in same if q.get("conf", 0) >= 0.5]
                if sure:
                    o = dict(sure[0], robot_mm=o["robot_mm"])
            if o.get("conf", 0) >= 0.5 and any(q.get("cls") != o.get("cls") and q.get("conf", 0) >= 0.5 for q in same):
                # 只有兩張都有把握、卻認成不同類別才算矛盾；另一張自己也看不清楚（< 0.5）就照有把握的這張
                # （2026-12-20 實機：寶特瓶 0.77 塑膠，另一張 0.49 認成金屬，被判成看不清楚沒撿）
                # 兩張照片認成不同類別：不確定，不撿（2026-12-20 實機：玻璃瓶這張認玻璃、下一張認紙，放錯桶）
                o = dict(o, conf=0.49, note=(o.get("note", "") + " 兩張照片認成不同類別").strip())
            out.append(o)
        else:
            all_ok = False
    return out, all_ok


def make_detector(kind, model="own+edwin", device=None, cfg=None):
    cfg = cfg or load_config()
    if kind == "color":
        return ColorDetector(cfg)
    if kind == "block":
        from eco_robot.vision.blocks import BlockDetector
        det = BlockDetector(cfg, load_calib(cfg["calib"]))
        if not len(det.clf):
            raise SystemExit(f"圖片積木還沒有參考圖（{det.clf.dir}）：先跑 python -m eco_robot.vision.blocks --enroll <類別> 或 --import")
        return det
    from eco_robot.vision.model_zoo import load_detector
    return load_detector(model, 0.35, device)


def draw(color, objs, rejected=()):
    """綠框＝要撿的、橘框＝看到但不撿的、灰框＝顏色像但形狀不是積木（已略過）。"""
    vis = color.copy()
    for o in rejected:
        x1, y1, x2, y2 = (int(v) for v in o["box"])
        cv2.rectangle(vis, (x1, y1), (x2, y2), (150, 150, 150), 1)
        cv2.putText(vis, "skip", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
    for o in objs:
        x1, y1, x2, y2 = (int(v) for v in o["box"])
        c = (0, 200, 0) if o["suction"] else (0, 200, 255)
        cv2.rectangle(vis, (x1, y1), (x2, y2), c, 2)
        p = o["robot_mm"]
        txt = f"{o['cls']} {o['conf']:.2f}" + (f" ({p[0]:.0f},{p[1]:.0f},{p[2]:.0f})" if p else " no depth")
        cv2.putText(vis, txt, (x1, max(12, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 2)
    return vis


SYN_BLOCKS = [("Red", 145.0, -215.0), ("Green", 150.0, -65.0), ("Blue", 255.0, 15.0), ("Red", 130.0, 80.0)]  # 撿取區內（離邊界 20 mm 以上）
BGR = {"Red": (30, 30, 220), "Green": (40, 190, 40), "Blue": (200, 60, 20)}


def synthetic_frame(calib, cfg, blocks=SYN_BLOCKS, size_mm=25.0, intr=None, sides=False, yaw_deg=0.0):
    """用手眼標定反推出的假畫面：灰色桌面上放幾個 20 mm 高的彩色積木（測試沒有相機時的整條流程）。
    每個像素的視線先和積木頂面（z = 桌面 + 20）求交點，落在積木範圍內就是積木，否則是桌面。
    blocks 的每一項是 (顏色, x, y) 或 (顏色, x, y, 離桌面的高度 mm)：後者是吸在吸盤上、懸空的積木（只畫頂面）。
    sides=True：連看得到的側面也畫（疊很多層水平切片近似），像真的相機一樣側面也有顏色。
    yaw_deg：每個積木的邊和手臂 x 軸夾幾度。"""
    R, t = calib
    intr = intr or Intrinsics(640, 480, 430.0, 430.0, 320.0, 240.0)
    u, v = np.meshgrid(np.arange(intr.width), np.arange(intr.height))
    ray = np.dstack([(u - intr.ppx) / intr.fx, (v - intr.ppy) / intr.fy, np.ones(u.shape)])   # z = 1
    rz = ray @ R[2]                                                    # 視線在手臂 z 方向的分量
    zt, bh = cfg["z_table"], cfg.get("block_height_mm", 20.0)
    depth = (zt - t[2]) / rz                                           # 和桌面的交點深度（mm）
    color = np.full((intr.height, intr.width, 3), 150, np.uint8)
    ca, sa = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    for name, bx, by, *lift in blocks:
        z0 = zt + (lift[0] if lift else 0.0)
        for zh in (np.linspace(z0, z0 + bh, 21) if sides else [z0 + bh]):
            d_top = (zh - t[2]) / rz
            p_top = (ray * d_top[..., None]) @ R.T + t
            qx, qy = p_top[..., 0] - bx, p_top[..., 1] - by
            m = (np.abs(ca * qx + sa * qy) <= size_mm / 2) & (np.abs(-sa * qx + ca * qy) <= size_mm / 2) & (d_top < depth)
            depth[m], color[m] = d_top[m], BGR.get(name, name) if isinstance(name, str) else name
    return color, (depth / 1000.0).astype(np.float32), intr


def main(a):
    cfg = load_config()
    if a.make_synthetic:
        color, depth, intr = synthetic_frame(load_calib(cfg["calib"]), cfg)
        save_frame(a.make_synthetic, "synthetic_blocks", color, depth, intr)
        print("假畫面 →", a.make_synthetic, "積木（手臂座標 mm）：", SYN_BLOCKS)
        return
    loc = HandEyeLocator(make_detector(a.detector, a.model, a.device, cfg), load_calib(cfg["calib"]), cfg)
    src = open_source(a.source, cfg)
    try:
        while True:
            color, depth = src.read()
            objs = loc.locate(color, depth, src.intr)
            cv2.imshow("hand-eye detect  [s]=save  [p]=print  [q]=quit", draw(color, objs))
            k = cv2.waitKey(1 if not a.source else 0) & 0xFF
            if k == ord("q"):
                break
            if k == ord("p") or a.source:
                for o in objs:
                    print(f"  {o['zh']} {o['conf']:.2f} 手臂座標(mm)={o['robot_mm']} {o['note']}")
            if k == ord("s"):
                color, depth = src.read_avg(5)
                name = time.strftime("%Y%m%d_%H%M%S")
                save_frame(os.path.join(OUT, "captures_handeye"), name, color, depth, src.intr)
                print("存檔", name)
    finally:
        src.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", choices=["block", "yolo", "color"], default="block")
    ap.add_argument("--model", default="own+edwin")
    ap.add_argument("--source", default=None, help="離線影像資料夾（預設 D405）")
    ap.add_argument("--device", default=None)
    ap.add_argument("--make-synthetic", metavar="資料夾", help="不開相機：用手眼標定產生一張假的積木畫面存到資料夾（測試用）")
    main(ap.parse_args())
