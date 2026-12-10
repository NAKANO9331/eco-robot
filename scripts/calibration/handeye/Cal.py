import cv2
import numpy as np
import pyrealsense2 as rs

pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

profile = pipeline.start(config)
intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()

clicked_pt = None
def mouse_callback(event, x, y, flags, param):
    global clicked_pt
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_pt = (x, y)

cv2.namedWindow("D405 Calibration")
cv2.setMouseCallback("D405 Calibration", mouse_callback)

try:
    while True:
        frames = pipeline.wait_for_frames()
        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()
        if not depth_frame or not color_frame:
            continue

        img = np.asanyarray(color_frame.get_data())

        if clicked_pt:
            u, v = clicked_pt
            # 取 3x3 區域中位數深度，避免斜向邊緣單點雜訊
            depths = []
            for du in range(-1, 2):
                for dv in range(-1, 2):
                    d = depth_frame.get_distance(u + du, v + dv)
                    if d > 0:
                        depths.append(d)
            if depths:
                dist_m = float(np.median(depths))
                pt_3d = rs.rs2_deproject_pixel_to_point(intrinsics, [u, v], dist_m)
                xc, yc, zc = [c * 1000.0 for c in pt_3d]
                print(f"像素({u},{v}) -> 相機3D(mm): [{xc:.2f}, {yc:.2f}, {zc:.2f}]")
                cv2.circle(img, (u, v), 5, (0, 0, 255), -1)
                cv2.putText(img, f"({xc:.1f}, {yc:.1f}, {zc:.1f})", (u+10, v),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            clicked_pt = None

        cv2.imshow("D405 Calibration", img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
finally:
    pipeline.stop()
    cv2.destroyAllWindows()