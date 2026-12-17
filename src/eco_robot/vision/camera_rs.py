"""
固定 RGB-D 相機介面
==================
RealSenseCamera：Intel RealSense（D435/D455…），深度對齊到彩色、讀出出廠內參。
    macOS：pip install pyrealsense2-macosx   （可能需要 sudo 執行才能存取 USB）
    Linux / Windows：pip install pyrealsense2
FileCamera：讀取先前存下的 RGB + 深度，無相機時離線測試用。

另可當工具使用，擷取影像來建立自己的資料集或離線測試：
    python -m eco_robot.vision.camera_rs --capture captures/      # 空白鍵存檔，q 離開
存檔格式：<name>.jpg（彩色）、<name>_depth.png（16-bit，單位 mm）、camera_intrinsics.json
"""
import argparse
import glob
import json
import os
import time

import cv2
import numpy as np

from eco_robot.vision.perception3d import Camera


class RealSenseCamera:
    def __init__(self, width=640, height=480, fps=30, serial=None, filters=True):
        try:
            import pyrealsense2 as rs
        except ImportError as e:
            raise SystemExit("找不到 pyrealsense2。macOS：pip install pyrealsense2-macosx；"
                             "其他系統：pip install pyrealsense2") from e
        self.rs = rs
        self.pipe = rs.pipeline()
        cfg = rs.config()
        if serial:
            cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        prof = self.pipe.start(cfg)
        sensor = prof.get_device().first_depth_sensor()
        self.depth_scale = sensor.get_depth_scale()
        if sensor.supports(rs.option.visual_preset):          # High Accuracy：較少錯誤深度
            try:
                sensor.set_option(rs.option.visual_preset, 3)
            except Exception:
                pass
        self.align = rs.align(rs.stream.color)
        intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.camera = Camera([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]],
                             intr.width, intr.height, dist=list(intr.coeffs))
        # 深度後處理：空間平滑 + 時間平滑（對齊到彩色後再做）。
        # 不開補洞：補洞會在物體邊緣填入假深度，讓物體看起來變大。
        self.filters = [rs.spatial_filter(), rs.temporal_filter()] if filters else []
        for _ in range(30):                                     # 等自動曝光穩定
            self.pipe.wait_for_frames()

    def read(self):
        """回傳 (bgr uint8, depth_m float32)，深度已對齊彩色，無效值為 0。"""
        frames = self.align.process(self.pipe.wait_for_frames())
        depth = frames.get_depth_frame()
        for f in self.filters:
            depth = f.process(depth)
        color = np.asanyarray(frames.get_color_frame().get_data()).copy()
        d = np.asanyarray(depth.get_data()).astype(np.float32)
        return color, d * self.depth_scale

    def read_avg(self, n=5):
        """連拍 n 張取深度中位數（忽略 0），靜態場景可大幅降低深度雜訊。"""
        colors, depths = [], []
        for _ in range(n):
            c, d = self.read()
            colors.append(c)
            depths.append(d)
        D = np.stack(depths).astype(np.float32)
        D[D <= 0] = np.nan
        with np.errstate(all="ignore"):
            med = np.nanmedian(D, axis=0)
        return colors[-1], np.nan_to_num(med, nan=0.0).astype(np.float32)

    def stop(self):
        self.pipe.stop()


class FileCamera:
    """離線來源：資料夾中的 *.jpg + *_depth.png + camera_intrinsics.json。"""

    def __init__(self, folder):
        with open(os.path.join(folder, "camera_intrinsics.json"), encoding="utf-8") as fh:
            self.camera = Camera.from_dict(json.load(fh))
        self.files = sorted(f for f in glob.glob(os.path.join(folder, "*.jpg")))
        if not self.files:
            raise SystemExit(f"{folder} 中沒有 .jpg")
        self.i = 0

    def read(self):
        f = self.files[self.i % len(self.files)]
        self.i += 1
        color = cv2.imread(f)
        dp = f[:-4] + "_depth.png"
        depth = cv2.imread(dp, cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0 \
            if os.path.exists(dp) else np.zeros(color.shape[:2], np.float32)
        return color, depth

    def read_avg(self, n=1):
        return self.read()

    def stop(self):
        pass


def open_camera(source=None, **kw):
    """source=None → RealSense；資料夾路徑 → FileCamera。"""
    return FileCamera(source) if source else RealSenseCamera(**kw)


def save_frame(folder, name, color, depth_m):
    cv2.imwrite(os.path.join(folder, name + ".jpg"), color, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(os.path.join(folder, name + "_depth.png"),
                np.clip(depth_m * 1000, 0, 65535).astype(np.uint16))


def capture(folder, avg):
    os.makedirs(folder, exist_ok=True)
    cam = RealSenseCamera()
    with open(os.path.join(folder, "camera_intrinsics.json"), "w", encoding="utf-8") as fh:
        json.dump(cam.camera.to_dict(), fh, indent=1)
    print("空白鍵：存檔　q：離開")
    try:
        while True:
            color, depth = cam.read()
            vis = cv2.applyColorMap(cv2.convertScaleAbs(depth * 1000, alpha=0.15),
                                    cv2.COLORMAP_JET)
            cv2.imshow("capture", np.hstack([color, vis]))
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord(" "):
                if avg > 1:
                    color, depth = cam.read_avg(avg)
                name = time.strftime("%Y%m%d_%H%M%S")
                save_frame(folder, name, color, depth)
                print("存檔", name)
    finally:
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True, help="存檔資料夾")
    ap.add_argument("--avg", type=int, default=5, help="存檔時深度取幾張中位數")
    a = ap.parse_args()
    capture(a.capture, a.avg)
