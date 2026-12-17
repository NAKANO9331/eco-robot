"""相機有沒有被碰動（vision/camera_check）：同一張畫面不擋，平移 20 像素要擋。"""
import cv2
import numpy as np

from eco_robot.vision import camera_check


def scene(seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((720, 1280, 3), 230, np.uint8)
    for x in range(0, 1280, 40):
        cv2.line(img, (x, 0), (x, 719), (90, 90, 90), 1)
    for y in range(0, 720, 40):
        cv2.line(img, (0, y), (1279, y), (90, 90, 90), 1)
    for _ in range(300):                                    # 墊子上的刻度、字：讓特徵點不會全是重複的格線
        p = tuple(int(v) for v in rng.integers([0, 0], [1280, 720]))
        cv2.putText(img, str(int(rng.integers(0, 99))), p, cv2.FONT_HERSHEY_SIMPLEX, 0.5, tuple(int(c) for c in rng.integers(0, 200, 3)), 1)
    return img


def test_same_view_passes_and_moved_view_is_caught(tmp_path):
    ref = scene()
    cfg = {"camera_check": {"ref": str(tmp_path / "ref.png"), "max_shift_px": 6.0}}
    camera_check.save_reference(cfg, ref)
    ok, px, why = camera_check.check(cfg, ref.copy())
    assert ok and px < 1.0 and why == ""
    moved = cv2.warpAffine(ref, np.float32([[1, 0, 20], [0, 1, 8]]), (1280, 720), borderValue=(230, 230, 230))
    ok, px, why = camera_check.check(cfg, moved)
    assert not ok and 19 < px < 25 and "碰動" in why


def test_no_reference_does_not_block(tmp_path):
    cfg = {"camera_check": {"ref": str(tmp_path / "none.png")}}
    ok, px, why = camera_check.check(cfg, scene())
    assert ok and px is None and "參考照片" in why


def test_dark_view_is_reported(tmp_path):
    ref = scene()
    cfg = {"camera_check": {"ref": str(tmp_path / "ref.png")}}
    camera_check.save_reference(cfg, ref)
    ok, px, why = camera_check.check(cfg, (ref * 0.03).astype(np.uint8))
    assert not ok and "太暗" in why
