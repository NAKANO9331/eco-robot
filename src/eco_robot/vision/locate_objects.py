"""
固定相機垃圾辨識與 3D 定位（主程式）
====================================
RealSense 彩色 → YOLOv8 分割（真實垃圾資料訓練）→ 遮罩內深度反投影
→ 機器人基座座標的物體位置、尺寸、朝向 → 俯視抓取點 → 對應的分類桶

    python -m eco_robot.vision.locate_objects                         # 即時，開視窗
    python -m eco_robot.vision.locate_objects --json out/objects.json # 每次更新寫出 JSON 給機器人程式
    python -m eco_robot.vision.locate_objects --source captures/      # 離線影像
    python -m eco_robot.vision.locate_objects --once                  # 只拍一次（深度取多張中位數）並列出結果
    python -m eco_robot.vision.locate_objects --model own             # 換模型（預設 own+edwin 集成，見 model_zoo.py）

先完成：calibrate_camera.py run（config/camera.json）；模型見 model_zoo.py。
在自己的程式中使用：
    from eco_robot.vision.locate_objects import TrashLocator
    loc = TrashLocator("own+edwin")
    objs = loc.locate(color_bgr, depth_m)   # [{'cls','center','grasp','bin',...}]
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

from eco_robot.paths import ROOT
from eco_robot.vision.grasp import plan_grasp, plan_suction, split_others
from eco_robot.vision.perception3d import Camera, format_pose, height_above, largest_component, object_pose
from eco_robot.vision.trash_classes import CLASS_ZH

FALLBACK_H = 0.03          # 無深度時假設的物體高度 (m)，約為瓶身直徑
from eco_robot.vision.model_zoo import COLORS  # noqa: E402  各類顏色與 demo、compare 一致


class TrashLocator:
    def __init__(self, model="own+edwin",
                 camera_json=os.path.join(ROOT, "config", "camera.json"),
                 bins_json=os.path.join(ROOT, "config", "bins.json"),
                 conf=0.4, min_height=0.008, device=None):
        """model：model_zoo.py 的模型名稱，或用 + 組成集成，例如 'own+edwin'。"""
        from eco_robot.vision.model_zoo import load_detector
        if not os.path.exists(camera_json):
            raise SystemExit("找不到 config/camera.json，請先執行  python scripts/calibration/calibrate_aruco.py run")
        with open(camera_json, encoding="utf-8") as fh:
            cfg = json.load(fh)
        self.cam = Camera.from_dict(cfg)
        p = cfg.get("table_plane", [0, 0, 1, 0])
        self.plane = (np.array(p[:3], float), float(p[3]))
        self.bins, self.pick = {}, ["paper", "paper_container", "plastic", "metal", "glass"]
        if os.path.exists(bins_json):
            with open(bins_json, encoding="utf-8") as fh:
                bcfg = json.load(fh)
            self.bins = bcfg.get("bins", {})
            self.pick = bcfg.get("pick", self.pick)
        self.detector = load_detector(model, conf, device)
        self.conf, self.min_height, self.device = conf, min_height, device

    def table_z(self, x, y):
        n, d = self.plane
        return float(-(n[0] * x + n[1] * y + d) / n[2])

    def rays_to_height(self, pix, height):
        """像素視線與「離桌面 height」平面的交點 → (N,3) = (x, y, height)。"""
        n, d = self.plane
        rays = self.cam.to_world(self.cam.deproject(pix[:, 1].astype(float),
                                                     pix[:, 0].astype(float), np.ones(len(pix))))
        o = self.cam.position
        dirs = rays - o
        t = (height - d - o @ n) / (dirs @ n)
        p = o + t[:, None] * dirs
        return np.c_[p[:, :2], np.full(len(p), height)]

    def locate(self, color, depth_m):
        H, W = depth_m.shape
        if (W, H) != (self.cam.width, self.cam.height):
            raise ValueError(f"影像 {W}x{H} 與標定 {self.cam.width}x{self.cam.height} 不同")
        world = self.cam.world_map(depth_m)
        flat = world.reshape(-1, 3)
        h = height_above(self.plane, flat).reshape(H, W)
        valid = np.isfinite(h)
        high = valid & (np.nan_to_num(h, nan=-1) > self.min_height)

        dets = self.detector.predict(color)
        kernel = np.ones((3, 3), np.uint8)
        out = []
        for d in dets:
            if d.mask is not None:
                # 邊緣像素的深度常混到背景（flying pixels），先內縮再取高於桌面的部分
                m8 = d.mask.astype(np.uint8)
                core = cv2.erode(m8, kernel, iterations=2).astype(bool) & high
            else:
                # 只有框的模型：框內高於桌面的最大連通區當作物體
                x1, y1, x2, y2 = [int(round(v)) for v in d.box]
                m8 = np.zeros((H, W), np.uint8)
                m8[max(0, y1):min(H, y2), max(0, x1):min(W, x2)] = 1
                core = m8.astype(bool) & high
            pix = largest_component(core, min_size=15)
            depth_ok = pix is not None
            if depth_ok:
                pts = world[pix[:, 0], pix[:, 1]]
                hts = h[pix[:, 0], pix[:, 1]]
                local = np.c_[pts[:, :2], hts]                # (x, y, 離桌面高度)
            else:
                # 透明寶特瓶、玻璃瓶常沒有有效深度（紅外線穿透）：
                # 改用遮罩像素的視線與「桌面上方 FALLBACK_H」平面的交點估計位置
                pix = largest_component(cv2.erode(m8, kernel, iterations=2).astype(bool), 15)
                if pix is None:
                    continue
                local = self.rays_to_height(pix, FALLBACK_H)
            pose = object_pose(local)
            # 斜視看得到朝向相機的側面，xy 中心會偏向相機；改用頂面附近的點求中心
            top = local[local[:, 2] >= pose["top_z"] - max(0.006, 0.05 * pose["top_z"])]
            if len(top) >= 10:
                cx, cy = top[:, :2].mean(0)
                pose["center"] = (float(cx), float(cy), pose["center"][2])
            cx, cy, cz = pose["center"]
            # 障礙物 = 其他高於桌面的點（排除本物體遮罩外擴一圈，避免把自己的邊緣當障礙）
            others = world[high & ~cv2.dilate(m8, kernel, iterations=3).astype(bool)][:, :2]
            if depth_ok:
                g = plan_grasp(local, split_others(local[:, :2], others), center_xy=(cx, cy))
            else:                                             # 無深度：沿短軸夾中心
                yaw = (pose["yaw"] + np.pi / 2) % np.pi - np.pi / 2
                g = dict(x=cx, y=cy, height=0.7 * FALLBACK_H, yaw=float(yaw),
                         width=float(min(pose["size"][1], 0.07)))
            sp = plan_suction(local, center_xy=(cx, cy)) if depth_ok else \
                dict(x=cx, y=cy, height=FALLBACK_H, flat=False)
            if sp is not None:
                sp["z"] = sp.pop("height") + self.table_z(sp["x"], sp["y"])
            pose["center"] = (cx, cy, cz + self.table_z(cx, cy))  # 轉回機器人座標
            if g is not None:
                g["z"] = g.pop("height") + self.table_z(g["x"], g["y"])
            name = d.cls
            out.append(dict(cls=name, zh=CLASS_ZH.get(name, name), conf=float(d.conf),
                            source=d.source, raw=d.raw,
                            center=[round(v, 4) for v in pose["center"]],
                            size=[round(v, 4) for v in pose["size"]],
                            yaw=round(pose["yaw"], 4), grasp=g, suction=sp,
                            top_z=round(pose["top_z"] + self.table_z(cx, cy), 4),
                            bin=self.bins.get(name),
                            n_points=pose["n_points"], depth_ok=depth_ok, pixels=pix))
        return out


def draw(color, objs, cam):
    vis = color.copy()
    overlay = vis.copy()
    for o in objs:
        col = COLORS.get(o["cls"], (255, 255, 255))
        overlay[o["pixels"][:, 0], o["pixels"][:, 1]] = col
    vis = cv2.addWeighted(overlay, 0.45, vis, 0.55, 0)
    for o in objs:
        col = COLORS.get(o["cls"], (255, 255, 255))
        u, v = cam.project(np.array([o["center"]]))[0]
        cv2.drawMarker(vis, (int(u), int(v)), (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
        x, y, z = o["center"]
        cv2.putText(vis, f"{o['cls']} {o['conf']:.2f}", (int(u) + 8, int(v) - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        cv2.putText(vis, f"({x:.3f},{y:.3f},{z:.3f})", (int(u) + 8, int(v) - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        sp = o.get("suction")
        if sp is not None:                                    # 吸取點（綠 = 平面、黃 = 非平面）
            su, sv = cam.project(np.array([[sp["x"], sp["y"], sp["z"]]]))[0]
            cv2.circle(vis, (int(su), int(sv)), 6, (0, 255, 0) if sp["flat"] else (0, 255, 255), 2)
        g = o["grasp"]
        if g is not None:                                     # 夾爪閉合方向
            d = np.array([np.sin(g["yaw"]), -np.cos(g["yaw"])]) * g["width"] / 2
            ends = cam.project(np.array([[g["x"] + d[0], g["y"] + d[1], g["z"]],
                                         [g["x"] - d[0], g["y"] - d[1], g["z"]]]))
            cv2.line(vis, tuple(np.int32(ends[0])), tuple(np.int32(ends[1])), (0, 0, 255), 2)
    return vis


def to_json(objs):
    return [{k: v for k, v in o.items() if k != "pixels"} for o in objs]


def print_objects(objs):
    print(f"\n偵測到 {len(objs)} 個物體（機器人基座座標，m）")
    for o in objs:
        print(f"  [{o['zh']}] " + format_pose(o["cls"], dict(
            center=o["center"], size=o["size"], yaw=o["yaw"])) + f"  信心 {o['conf']:.2f}")
        g = o["grasp"]
        print("      夾取點 " + (f"x={g['x']:+.3f} y={g['y']:+.3f} z={g['z']:+.3f} "
                              f"yaw={np.degrees(g['yaw']):+.0f}° 寬 {g['width']*100:.1f} cm"
                              if g else "無可行夾取（太寬或被擋住）")
              + (f"  → 放到 {o['bin']}" if o["bin"] else ""))
        sp = o.get("suction")
        print("      吸取點 " + (f"x={sp['x']:+.3f} y={sp['y']:+.3f} z={sp['z']:+.3f}"
                              + ("" if sp["flat"] else "（頂部不平，可能吸不牢）")
                              if sp else "無")
              + ("" if o["depth_ok"] else "  ⚠ 無有效深度（透明物體？），位置為估計值"))


def main(a):
    from eco_robot.vision.camera_rs import open_camera
    loc = TrashLocator(a.model, conf=a.conf, device=a.device)
    src = open_camera(a.source)
    if (src.camera.width, src.camera.height) != (loc.cam.width, loc.cam.height):
        raise SystemExit("相機解析度與標定時不同，請重新標定")
    try:
        while True:
            color, depth = src.read_avg(a.avg) if (a.once or a.avg > 1) else src.read()
            t = time.time()
            objs = loc.locate(color, depth)
            dt = time.time() - t
            if a.json:
                os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
                with open(a.json, "w", encoding="utf-8") as fh:
                    json.dump(dict(time=time.time(), objects=to_json(objs)), fh,
                              ensure_ascii=False, indent=1)
            if a.once:
                print_objects(objs)
                cv2.imwrite(os.path.join(ROOT, "out", "last_locate.jpg"), draw(color, objs, loc.cam))
                print("→ last_locate.jpg")
                break
            vis = draw(color, objs, loc.cam)
            cv2.putText(vis, f"{1000*dt:.0f} ms  [p]=print  [q]=quit", (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.imshow("trash 3D locate", vis)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("p"):
                print_objects(objs)
    finally:
        src.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="own+edwin",
                    help="own、edwin，或用 + 集成（預設 own+edwin）")
    ap.add_argument("--source", default=None, help="離線資料夾（camera_rs.py --capture 的輸出）")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--avg", type=int, default=1, help="深度取幾張中位數（--once 時預設 10）")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--json", default=None, help="結果寫到此 JSON 檔")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    if a.once and a.avg == 1:
        a.avg = 10
    main(a)
