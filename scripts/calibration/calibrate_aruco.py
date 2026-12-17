"""
固定相機外參標定（eye-to-hand）：求相機在機器人基座座標中的位置與朝向
=====================================================================
使用 OpenCV ArUco 標記 + solvePnP。步驟：

1) 產生並列印標記（務必 100% 原尺寸列印，用尺量一下 40 mm 刻度）
       python scripts/calibration/calibrate_aruco.py markers            # → calibration/markers_A4.png
2) 把 4~8 張標記平貼在桌面上，盡量分散在相機視野的四角與中央
3) 量測每張標記「中心」在機器人基座座標的位置 (m)：
       python -m eco_robot.arm.mirobot jog
   用鍵盤把吸盤尖端移到標記中心（剛好碰到紙面），輸入 save <ID> 自動寫入
   config/markers_world.json。手臂到不了的標記可用尺量，再手動填入。
4) 執行標定（相機不能再移動；移動後要重做）
       python scripts/calibration/calibrate_aruco.py run                # → config/camera.json
   離線測試：python scripts/calibration/calibrate_aruco.py run --source captures/

標定後會用深度圖檢查每個標記的 3D 誤差，並擬合桌面平面一起存檔。
"""
import argparse
import json
import os

import cv2
import numpy as np

from eco_robot.paths import ROOT
from eco_robot.vision.camera_rs import open_camera
from eco_robot.vision.perception3d import ARUCO_DICT, calibrate_extrinsics, detect_markers, fit_plane_ransac, make_marker_image

MARKERS_JSON = os.path.join(ROOT, "config", "markers_world.json")
CAMERA_JSON = os.path.join(ROOT, "config", "camera.json")

TEMPLATE = {
    "dictionary": ARUCO_DICT,
    "marker_size_mm": 60,
    "說明": "markers 的值是每張標記『中心』在機器人基座座標的位置 [x, y, z]（公尺）。"
            "用 `python -m eco_robot.arm.mirobot jog` 把吸盤尖端移到標記中心後 save <ID>。至少 4 張，越分散越準。",
    "markers": {"0": [0.12, 0.10, 0.0], "1": [0.12, -0.10, 0.0], "2": [0.20, 0.10, 0.0],
                "3": [0.20, -0.10, 0.0], "4": [0.24, 0.03, 0.0], "5": [0.24, -0.03, 0.0]},
}


def make_markers(a):
    """A4 300 dpi，每頁 2×3 張，附 ID 與 10 mm 刻度供檢查列印比例。"""
    dpi, mm = 300, 300 / 25.4
    W, H = int(210 * mm), int(297 * mm)
    px = int(a.size_mm * mm)
    out_dir = os.path.join(ROOT, "config", "calibration")
    os.makedirs(out_dir, exist_ok=True)
    ids = list(range(a.count))
    pages = [ids[i:i + 6] for i in range(0, len(ids), 6)]
    for p, page in enumerate(pages, 1):
        sheet = np.full((H, W), 255, np.uint8)
        for k, mid in enumerate(page):
            m = make_marker_image(mid, px, border_ratio=0.0)
            cx = int((k % 2 + 0.5) * W / 2)
            cy = int((k // 2 + 0.5) * H / 3)
            x0, y0 = cx - px // 2, cy - px // 2
            sheet[y0:y0 + px, x0:x0 + px] = m
            cv2.putText(sheet, f"ID {mid}  ({a.size_mm:g} mm)", (x0, y0 + px + int(12 * mm)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.6, 0, 3)
            t = int(6 * mm)                                   # 邊緣中點刻線：連線交點即中心
            for (x1, y1, x2, y2) in ((cx, y0 - t, cx, y0 - int(mm)), (cx, y0 + px + int(mm), cx, y0 + px + t // 2),
                                     (x0 - t, cy, x0 - int(mm), cy), (x0 + px + int(mm), cy, x0 + px + t, cy)):
                cv2.line(sheet, (x1, y1), (x2, y2), 0, 3)
        y = int(14 * mm)                                       # 刻度尺
        cv2.line(sheet, (int(15 * mm), y), (int(15 * mm + a.size_mm * mm), y), 0, 4)
        cv2.putText(sheet, f"{a.size_mm:g} mm", (int(15 * mm), y - int(3 * mm)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, 0, 3)
        path = os.path.join(out_dir, f"markers_A4_p{p}.png")
        cv2.imwrite(path, sheet, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        _set_dpi(path, dpi)
        print("→", path)
    if not os.path.exists(MARKERS_JSON):
        os.makedirs(os.path.dirname(MARKERS_JSON), exist_ok=True)
        t = dict(TEMPLATE, marker_size_mm=a.size_mm)
        t["markers"] = {str(i): TEMPLATE["markers"].get(str(i), [0.0, 0.0, 0.0]) for i in ids}
        with open(MARKERS_JSON, "w", encoding="utf-8") as fh:
            json.dump(t, fh, indent=1, ensure_ascii=False)
        print("→", MARKERS_JSON, "（範例數值，請改成實測值）")
    print("列印時選「實際大小 / 100%」，不要「符合頁面」。")


def _set_dpi(path, dpi):
    try:
        from PIL import Image
        Image.open(path).save(path, dpi=(dpi, dpi))
    except Exception:
        pass


def depth_at(depth, u, v, r=3):
    patch = depth[max(0, int(v) - r):int(v) + r + 1, max(0, int(u) - r):int(u) + r + 1]
    patch = patch[patch > 0]
    return float(np.median(patch)) if len(patch) else 0.0


def run(a):
    with open(MARKERS_JSON, encoding="utf-8") as fh:
        cfg = json.load(fh)
    marker_world = {int(k): tuple(v) for k, v in cfg["markers"].items()}
    cam_src = open_camera(a.source)
    color, depth = cam_src.read_avg(a.frames)
    cam_src.stop()
    cam = cam_src.camera
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)

    T, info = calibrate_extrinsics(gray, cam, marker_world, cfg.get("dictionary", ARUCO_DICT))
    cam.T_world_cam = T
    print(f"使用標記 {info['ids']}，重投影誤差 {info['reproj_px']:.2f} px")
    print("相機位置 (m)：", np.round(T[:3, 3], 4))

    # 深度檢查：標記中心以深度反投影後，與實測座標的差距
    found = detect_markers(gray, cfg.get("dictionary", ARUCO_DICT))
    errs = []
    for i in info["ids"]:
        u, v = found[i]
        z = depth_at(depth, u, v)
        if z <= 0:
            continue
        p = cam.to_world(cam.deproject(np.array([u]), np.array([v]), np.array([z])))[0]
        e = p - np.array(marker_world[i])
        errs.append(np.linalg.norm(e))
        print(f"  標記 {i}: 誤差 {np.linalg.norm(e)*1000:5.1f} mm  (dx,dy,dz = "
              f"{e[0]*1000:+.1f}, {e[1]*1000:+.1f}, {e[2]*1000:+.1f} mm)")
    if errs:
        print(f"深度 + 外參 3D 誤差：平均 {np.mean(errs)*1000:.1f} mm，最大 {np.max(errs)*1000:.1f} mm")
        if np.mean(errs) > 0.01:
            print("⚠ 誤差超過 1 cm：檢查標記座標是否量錯、是否原尺寸列印、相機是否晃動")

    # 桌面平面
    world = cam.world_map(depth).reshape(-1, 3)
    table_z = float(np.median([marker_world[i][2] for i in info["ids"]]))
    near = world[np.isfinite(world).all(1) & (np.abs(world[:, 2] - table_z) < 0.03)]
    plane = fit_plane_ransac(near) if len(near) > 500 else (np.array([0, 0, 1.0]), -table_z)
    tilt = np.degrees(np.arccos(abs(plane[0][2])))
    print(f"桌面平面：法向量 {np.round(plane[0], 4)}（傾斜 {tilt:.2f}°），桌面高度約 {-plane[1]:.4f} m")

    os.makedirs(os.path.dirname(CAMERA_JSON), exist_ok=True)
    cam.save(CAMERA_JSON, table_plane=[*plane[0].tolist(), plane[1]],
             reproj_px=info["reproj_px"], marker_ids=info["ids"],
             depth_check_mm=[round(e * 1000, 1) for e in errs])
    print("→", CAMERA_JSON)

    vis = color.copy()                                       # 檢查圖：畫出世界座標軸
    o = cam.project(np.array([[0, 0, table_z], [0.1, 0, table_z], [0, 0.1, table_z],
                              [0, 0, table_z + 0.1]]))
    for k, c in zip((1, 2, 3), ((0, 0, 255), (0, 255, 0), (255, 0, 0))):
        cv2.arrowedLine(vis, tuple(np.int32(o[0])), tuple(np.int32(o[k])), c, 2)
    for i in info["ids"]:
        u, v = found[i]
        p = cam.project(np.array([marker_world[i]]))[0]
        cv2.circle(vis, (int(u), int(v)), 6, (0, 255, 255), 2)        # 偵測
        cv2.drawMarker(vis, (int(p[0]), int(p[1])), (255, 0, 255), cv2.MARKER_CROSS, 14, 2)
        cv2.putText(vis, str(i), (int(u) + 8, int(v) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 255), 2)
    path = os.path.join(ROOT, "out", "calib_check.jpg")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, vis)
    print("→", path, "（黃圈 = 偵測位置，紫十字 = 實測座標投影；兩者應重合。紅綠藍 = 基座 x y z 軸）")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("markers", help="產生可列印的標記")
    m.add_argument("--count", type=int, default=6)
    m.add_argument("--size-mm", type=float, default=40)
    r = sub.add_parser("run", help="執行標定")
    r.add_argument("--source", default=None, help="離線資料夾（預設用 RealSense）")
    r.add_argument("--frames", type=int, default=15, help="深度取幾張中位數")
    a = ap.parse_args()
    make_markers(a) if a.cmd == "markers" else run(a)
