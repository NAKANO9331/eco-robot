"""動態校準的幾何：找回已知的剛體變換；相機動了格子不動、墊子動了格子跟著動、手臂動了標定跟著改。"""
import math

import numpy as np
import pytest

from eco_robot.vision import dynamic_calib as dc


def rot_z(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])


def rot_x(deg):
    a = math.radians(deg)
    return np.array([[1.0, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


REF = dict(R=rot_x(160) @ rot_z(90), t=np.array([279.4, -3.6, 484.4]))   # 大約是實機的相機姿勢


def to_arm(R, t, cam):
    return R @ cam + t


def test_ransac_recovers_rigid_motion_with_outliers():
    rng = np.random.default_rng(1)
    A = rng.uniform(-150, 150, (300, 3)) + [0, 0, 420]
    R, t = rot_z(1.5) @ rot_x(-0.7), np.array([4.0, -2.5, 1.0])
    B = A @ R.T + t + rng.normal(0, 0.3, A.shape)
    B[:60] += rng.uniform(-40, 40, (60, 3))              # 動過的積木、手：離群點
    Re, te, inl = dc.ransac_rigid(A, B, 2.0)
    assert inl.sum() >= 230 and np.allclose(Re, R, atol=2e-3) and np.allclose(te, t, atol=0.5)


def test_camera_moved_keeps_cells_and_fixes_calibration():
    """相機動了：墊子和手臂在畫面裡一起動 T → 格子（手臂座標）不動；新標定把現在的相機點換回同一個手臂點。"""
    T = (rot_z(0.8) @ rot_x(0.5), np.array([3.0, -2.0, 1.5]))
    calib = dc.corrected_calib(REF, T)
    f, ang = dc.region_map(REF, calib, T)
    assert f(100.0, -169.0, 60.0) == pytest.approx((100.0, -169.0), abs=1e-6) and ang == pytest.approx(0.0, abs=1e-6)
    p_arm = np.array([180.0, 40.0, 80.0])
    cam_ref = REF["R"].T @ (p_arm - REF["t"])
    cam_now = T[0] @ cam_ref + T[1]
    assert to_arm(*calib, cam_now) == pytest.approx(p_arm, abs=1e-6)


def test_mat_moved_moves_cells_only():
    """只有墊子動了（在桌面上平移 5 mm、轉 1°）：標定不變，格子跟著墊子動。"""
    R0, t0 = REF["R"], REF["t"]
    M_arm = (rot_z(1.0), np.array([5.0, 0.0, 0.0]))        # 墊子在手臂座標的移動
    # 換成相機座標的變換：cam' = R0ᵀ (M (R0 cam + t0) + tm − t0)
    Rm = R0.T @ M_arm[0] @ R0
    tm = R0.T @ (M_arm[0] @ t0 + M_arm[1] - t0)
    I = (np.eye(3), np.zeros(3))
    calib = dc.corrected_calib(REF, I)
    f, ang = dc.region_map(REF, calib, (Rm, tm))
    x, y = 100.0, -169.0
    exp = M_arm[0] @ np.array([x, y, 60.0]) + M_arm[1]
    assert f(x, y, 60.0) == pytest.approx(tuple(exp[:2]), abs=1e-6) and ang == pytest.approx(1.0, abs=1e-6)


def test_arm_moved_changes_calibration_and_cells_follow():
    """只有手臂（底座）動了：墊子在相機裡不動；新標定下，墊子上的格子換成新的手臂座標。"""
    R0, t0 = REF["R"], REF["t"]
    B = (rot_z(-1.2), np.array([-4.0, 3.0, 0.0]))          # 底座在舊手臂座標裡的移動
    Ra = R0.T @ B[0] @ R0
    ta = R0.T @ (B[0] @ t0 + B[1] - t0)
    calib = dc.corrected_calib(REF, (Ra, ta))
    f, _ = dc.region_map(REF, calib, (np.eye(3), np.zeros(3)))
    cell_old = np.array([100.0, -169.0, 60.0])
    cell_new = B[0].T @ (cell_old - B[1])                  # 格子沒動，手臂座標系動了
    assert f(*cell_old) == pytest.approx(tuple(cell_new[:2]), abs=1e-6)


def test_inside_polygon_vectorized():
    poly = [[0, 0], [10, 0], [10, 10], [0, 10]]
    x = np.array([5.0, 15.0, -1.0, 9.9])
    y = np.array([5.0, 5.0, 5.0, 0.1])
    assert dc._inside(x, y, poly).tolist() == [True, False, False, True]
