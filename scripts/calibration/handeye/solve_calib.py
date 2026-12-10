from eco_robot.paths import CONFIG

CALIB = str(CONFIG / "calibration" / "hand_eye_calib.npz")  # 標定結果固定放在 config/calibration/
import numpy as np

# 1. 6組相機3D座標
cam_pts = np.array([
    [ 53.50,  92.99, 425.10],  # 點 1: 底圖 (15, -10)
    [-55.21, -49.56, 510.70],  # 點 2: 底圖 (15,  10)
    [-11.58, -73.33, 532.40],  # 點 3: 底圖 (20,  10)
    [ 96.30,  69.78, 442.60],  # 點 4: 底圖 (20, -10)
    [ -7.55,  20.56, 453.30],  # 點 5: 單層積木 (15, 0)
    [ 41.47, -25.67, 436.20],  # 點 6: 雙層積木 (20, 0)
], dtype=np.float64)

# 2. 對應的手臂座標(Z_桌面=42.8mm，積木高20.0mm)
robot_pts = np.array([
    [150.0, -100.0, 42.8],
    [150.0,  100.0, 42.8],
    [200.0,  100.0, 42.8],
    [200.0, -100.0, 42.8],
    [150.0,    0.0, 62.8],
    [200.0,    0.0, 82.8],
], dtype=np.float64)

def compute_rigid_transform(A, B):
    centroid_A = np.mean(A, axis=0)
    centroid_B = np.mean(B, axis=0)
    H = (A - centroid_A).T @ (B - centroid_B)
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[2, :] *= -1
        R = Vt.T @ U.T
    t = centroid_B - R @ centroid_A
    return R, t

R, t = compute_rigid_transform(cam_pts, robot_pts)

print("===誤差檢查(單位:mm)===")
errors = []
for i in range(len(cam_pts)):
    pred = R @ cam_pts[i] + t
    err = np.linalg.norm(pred - robot_pts[i])
    errors.append(err)
    print(f"點 {i+1}: 預測=({pred[0]:.1f}, {pred[1]:.1f}, {pred[2]:.1f}) | 實際={robot_pts[i]} | 誤差={err:.2f} mm")

print(f"\n平均誤差: {np.mean(errors):.2f} mm")

# 提供給之後的程式使用
np.savez(CALIB, R=R, t=t)
print("儲存轉換矩陣 : hand_eye_calib.npz")

# 誤差檢查
R4, t4 = compute_rigid_transform(cam_pts[:4], robot_pts[:4])
print("\n=== 使用底圖前4點做誤差檢查 ===")
for i in range(4):
    pred = R4 @ cam_pts[i] + t4
    err = np.linalg.norm(pred - robot_pts[i])
    print(f"點 {i+1}: 預測=({pred[0]:.1f}, {pred[1]:.1f}, {pred[2]:.1f}) | 誤差={err:.2f} mm")

# 儲存精準的4點轉換矩陣
np.savez(CALIB, R=R4, t=t4)
print("更新儲存4點轉換矩陣至 hand_eye_calib.npz")

# 確認Z軸方向是否正確朝上
print("驗證點5(單層):", np.round(R4 @ cam_pts[4] + t4, 1))
print("驗證點6(雙層):", np.round(R4 @ cam_pts[5] + t4, 1))