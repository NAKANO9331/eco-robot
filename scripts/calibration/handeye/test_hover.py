from eco_robot.paths import CONFIG

CALIB = str(CONFIG / "calibration" / "hand_eye_calib.npz")  # 標定結果固定放在 config/calibration/
import cv2
import numpy as np
import pyrealsense2 as rs
import wlkatapython as w

# 1. Load 4-point hand-eye calibration matrix
data = np.load(CALIB)
R, t = data["R"], data["t"]

# 2. Connect to WLkata Mirobot
PORT = "COM4"
arm = w.Mirobot(transport=w.Uart(), wait_idle=False, idle_timeout_ms=30000)
arm.connect(PORT)
print("State:", arm.get_state())

print("Connected. Homing...")
arm.homing()
arm.wait_until_idle()
arm.speed(2000)  # <--- 設定移動速度
print("Homing done! Click the top center of a block to test hover.")

# 3. Start RealSense D405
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

cv2.namedWindow("Click to Hover")
cv2.setMouseCallback("Click to Hover", mouse_callback)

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
            depths = [
                depth_frame.get_distance(u + du, v + dv)
                for du in range(-1, 2)
                for dv in range(-1, 2)
                if depth_frame.get_distance(u + du, v + dv) > 0
            ]
            if depths:
                dist_m = float(np.median(depths))
                pt_c = np.array(rs.rs2_deproject_pixel_to_point(intrinsics, [u, v], dist_m)) * 1000.0
                xr, yr, zr = R @ pt_c + t

                # Safety workspace check
                if 110 <= xr <= 240 and -130 <= yr <= 130 and 35 <= zr <= 150:
                    safe_z = zr + 30.0
                    print(f"Target: ({xr:.1f}, {yr:.1f}, {zr:.1f}) -> Hover Z={safe_z:.1f}")
                    arm.write_coordinate(
                        2, 0,
                        x=round(float(xr), 1),
                        y=round(float(yr), 1),
                        z=round(float(safe_z), 1),
                        a=0, b=5, c=0
                    )
                else:
                    print(f"Out of safe range, ignored: ({xr:.1f}, {yr:.1f}, {zr:.1f})")
            clicked_pt = None

        cv2.imshow("Click to Hover", img)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    pipeline.stop()
    cv2.destroyAllWindows()
    arm.close()