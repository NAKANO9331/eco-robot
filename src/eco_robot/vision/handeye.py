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
import glob
import json
import os
import time

import cv2
import numpy as np

from eco_robot.paths import ROOT

CFG_JSON = os.path.join(ROOT, "config", "handeye.json")
CLASS_ZH = {"paper": "紙類", "paper_container": "紙容器", "plastic": "塑膠類", "metal": "金屬類",
            "glass": "玻璃類", "general": "一般垃圾", "food_waste": "廚餘", "unknown": "看不出來的東西"}


def load_config(path=CFG_JSON):
    with open(path, encoding="utf-8") as fh:
        return {k: v for k, v in json.load(fh).items() if not k.startswith("說明")}


def load_calib(path):
    """hand_eye_calib.npz（Hand-eye/solve_calib.py 的輸出）：手臂(mm) = R @ 相機(mm) + t"""
    if not os.path.isabs(path):
        path = os.path.join(ROOT, path)
    if not os.path.exists(path):
        raise SystemExit(f"找不到手眼標定檔 {path}，請在 config/handeye.json 的 calib 設定路徑")
    d = np.load(path)
    return np.asarray(d["R"], float), np.asarray(d["t"], float)


# ============================================================ 相機
class Intrinsics:
    """針孔模型（D405 彩色與深度同一顆感測器，出廠畸變係數為 0）。"""

    def __init__(self, width, height, fx, fy, ppx, ppy):
        self.width, self.height = int(width), int(height)
        self.fx, self.fy, self.ppx, self.ppy = float(fx), float(fy), float(ppx), float(ppy)

    def to_dict(self):
        return dict(width=self.width, height=self.height, fx=self.fx, fy=self.fy, ppx=self.ppx, ppy=self.ppy)

    @classmethod
    def from_dict(cls, d):
        return cls(d["width"], d["height"], d["fx"], d["fy"], d["ppx"], d["ppy"])

    def cloud_mm(self, depth_m):
        """深度圖（公尺，0 = 沒有深度）→ 每個像素的相機座標 (H, W, 3) mm；沒有深度的為 NaN。"""
        h, w = depth_m.shape
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        z = depth_m.astype(np.float64) * 1000.0
        z[(depth_m <= 0.1) | (depth_m >= 1.0)] = np.nan       # 同 Hand-eye：只用 10 cm～1 m
        return np.dstack([(u - self.ppx) / self.fx * z, (v - self.ppy) / self.fy * z, z])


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
    """Hand-eye 的 HSV 顏色積木。回傳和 model_zoo.Det 相同欄位的物件。"""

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
    """影像＋深度 → 手臂座標的物體清單。detector 有 predict(bgr) → [Det]。"""

    def __init__(self, detector, calib, cfg):
        self.det, (self.R, self.t), self.cfg = detector, calib, cfg
        self.area = cfg["pick_area"]
        self.block_h = cfg.get("block_height_mm") if getattr(detector, "classes", None) else None

    def to_robot(self, pts_cam_mm):
        return pts_cam_mm @ self.R.T + self.t

    def in_area(self, x, y, z):
        a = self.area
        return a["x"][0] <= x <= a["x"][1] and a["y"][0] <= y <= a["y"][1] and a["z"][0] <= z <= a["z"][1]

    def locate(self, color, depth_m, intr):
        cloud = intr.cloud_mm(depth_m)
        zt, min_h = self.cfg["z_table"], self.cfg["min_height_mm"]
        out = []
        dets = self.det.predict(color, depth_m, intr) if getattr(self.det, "uses_depth", False) else self.det.predict(color)
        for d in dets:
            if d.mask is not None:
                m = cv2.erode(d.mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool)
            else:
                x1, y1, x2, y2 = (int(round(float(v))) for v in d.box)
                m = np.zeros(depth_m.shape, bool)
                m[max(0, y1):y2, max(0, x1):x2] = True
            pts = cloud[m]
            pts = pts[np.isfinite(pts).all(1)]
            o = dict(cls=d.cls, zh=CLASS_ZH.get(d.cls, d.cls), conf=float(d.conf), source=d.source, raw=d.raw,
                     box=[float(v) for v in d.box], depth_ok=False, suction=None, robot_mm=None,
                     center=[float("nan")] * 3, note="")
            if len(pts) >= 10:
                pr = self.to_robot(pts)
                pr = pr[pr[:, 2] > zt + min_h * 0.5]            # 只算高出桌面的部分（框裡的桌面不要）
                if len(pr) >= 5:
                    z_top = np.percentile(pr[:, 2], 80)            # 同 Hand-eye：80 百分位當頂面，往下 5 mm 內
                    top = pr[pr[:, 2] >= z_top - 5.0]
                    x, y, z = (float(v) for v in np.median(top, axis=0))
                    if self.block_h:                               # 積木：依層數鎖定頂面高度（Hand-eye 的做法）
                        z = zt + max(1, round((z - zt) / self.block_h)) * self.block_h
                    o.update(depth_ok=True, robot_mm=[round(x, 1), round(y, 1), round(z, 1)],
                             center=[x / 1000, y / 1000, (z + zt) / 2000])
                    if z < zt + min_h:
                        o["note"] = "太扁，吸盤吸不到"
                    elif not self.in_area(x, y, z):
                        o["note"] = "不在撿取區"
                    else:
                        o["suction"] = dict(x=x / 1000, y=y / 1000, z=z / 1000, flat=True)
            if not o["depth_ok"]:
                o["note"] = "沒有深度（透明或太近）"
            out.append(o)
        return out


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


def draw(color, objs):
    vis = color.copy()
    for o in objs:
        x1, y1, x2, y2 = (int(v) for v in o["box"])
        c = (0, 200, 0) if o["suction"] else (0, 200, 255)
        cv2.rectangle(vis, (x1, y1), (x2, y2), c, 2)
        p = o["robot_mm"]
        txt = f"{o['cls']} {o['conf']:.2f}" + (f" ({p[0]:.0f},{p[1]:.0f},{p[2]:.0f})" if p else " no depth")
        cv2.putText(vis, txt, (x1, max(12, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 2)
    return vis


SYN_BLOCKS = [("Red", 160.0, -30.0), ("Green", 190.0, 10.0), ("Blue", 150.0, 30.0), ("Red", 200.0, -40.0)]
BGR = {"Red": (30, 30, 220), "Green": (40, 190, 40), "Blue": (200, 60, 20)}


def synthetic_frame(calib, cfg, blocks=SYN_BLOCKS, size_mm=25.0, intr=None):
    """用手眼標定反推出的假畫面：灰色桌面上放幾個 20 mm 高的彩色積木（測試沒有相機時的整條流程）。
    每個像素的視線先和積木頂面（z = 桌面 + 20）求交點，落在積木範圍內就是積木，否則是桌面。"""
    R, t = calib
    intr = intr or Intrinsics(640, 480, 430.0, 430.0, 320.0, 240.0)
    u, v = np.meshgrid(np.arange(intr.width), np.arange(intr.height))
    ray = np.dstack([(u - intr.ppx) / intr.fx, (v - intr.ppy) / intr.fy, np.ones(u.shape)])   # z = 1
    rz = ray @ R[2]                                                    # 視線在手臂 z 方向的分量
    zt, top = cfg["z_table"], cfg["z_table"] + cfg.get("block_height_mm", 20.0)
    depth = (zt - t[2]) / rz                                           # 和桌面的交點深度（mm）
    color = np.full((intr.height, intr.width, 3), 150, np.uint8)
    d_top = (top - t[2]) / rz
    p_top = (ray * d_top[..., None]) @ R.T + t
    for name, bx, by in blocks:
        m = (np.abs(p_top[..., 0] - bx) <= size_mm / 2) & (np.abs(p_top[..., 1] - by) <= size_mm / 2)
        depth[m], color[m] = d_top[m], BGR[name]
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
                save_frame(os.path.join(ROOT, "out", "captures_handeye"), name, color, depth, src.intr)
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
