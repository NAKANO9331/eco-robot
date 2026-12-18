r"""圖片積木（eco_robot.vision.blocks）：假畫面上貼圖片的積木，任意角度、光線變暗加雜訊，都要認對類別、定位準確。
執行：.venv\Scripts\python.exe -m pytest"""
import os
import sys

import numpy as np
import pytest

from eco_robot.paths import DATASETS, ROOT
from eco_robot.vision import blocks as bv  # noqa: E402
from eco_robot.vision import handeye  # noqa: E402

# 桌面高度也固定：現場鋪了地毯、墊板會改 z_table，不該影響辨識器的測試
# 模擬積木位置也固定（和下面的固定相機姿勢、撿取區配套），不跟 bv.SYN_PICTURES（實機撿取區）走
PICS = [("plastic", 165.0, 10.0, 10.0), ("metal", 210.0, 15.0, 35.0), ("paper_container", 150.0, 60.0, -20.0),
        ("glass", 195.0, 65.0, 70.0), ("paper", 245.0, 35.0, 5.0), ("general", 205.0, 110.0, 50.0)]
CFG = dict(handeye.load_config(), z_table=42.8,                     # 模擬的桌面和撿取區固定，不跟實機設定檔走
           pick_area={"x": [120, 280], "y": [-150, 150], "z": [40, 140]})
# 固定的測試用相機姿勢（2026-12-14 以前的 Hand-eye 標定）：這裡測辨識器本身，不隨現場重新標定而改變結果
CALIB = (np.array([[0.8357402525104559, -0.41890037575858197, 0.3550502859076146],
                   [-0.5446412302038387, -0.7147967792764985, 0.4386701433856577],
                   [0.07002971294963997, -0.5599893209028752, -0.8255348567922058]]),
         np.array([-7.7747844219776425, -191.1235364761368, 441.287803001051]))
I640 = handeye.Intrinsics(640, 480, 430.0, 430.0, 320.0, 240.0)
I1280 = handeye.Intrinsics(1280, 720, 645.0, 645.0, 640.0, 360.0)
KINDS = ("plastic", "paper", "paper_container", "metal", "glass", "general")


@pytest.fixture(scope="module")
def src_refs(tmp_path_factory):
    """參考圖＝印出來的原圖（--import 的做法）"""
    d = tmp_path_factory.mktemp("refs_src")
    for k in KINDS:
        bv._imwrite(str(d / k / f"{bv.ITEM_ZH[k]}_src.png"), bv.ref_from_source(bv.icon(k), CFG["block"]["inset"]))
    return str(d)


def locate(refs, blocks=PICS, intr=I640, **kw):
    color, depth, intr = bv.synthetic_frame(CALIB, CFG, blocks, intr=intr, **kw)
    det = bv.BlockDetector(CFG, CALIB, bv.PictureClassifier(refs))
    return handeye.HandEyeLocator(det, CALIB, CFG).locate(color, depth, intr), det


def nearest(objs, x, y):
    return min(objs, key=lambda o: np.hypot(o["robot_mm"][0] - x, o["robot_mm"][1] - y))


@pytest.mark.parametrize("intr", [I640, I1280], ids=["640x480", "1280x720"])
@pytest.mark.parametrize("light", [dict(), dict(gain=0.75, noise=6.0)], ids=["normal", "dark+noise"])
def test_pictures_classified_and_located(src_refs, intr, light):
    objs, _ = locate(src_refs, intr=intr, **light)
    assert len(objs) == len(PICS)
    top = CFG["z_table"] + CFG["block_height_mm"]
    for kind, x, y, _ in PICS:
        o = nearest(objs, x, y)
        assert o["cls"] == kind and o["raw"] == bv.ITEM_ZH[kind] and o["conf"] >= 0.5, o
        assert np.hypot(o["robot_mm"][0] - x, o["robot_mm"][1] - y) < 2.0 and o["robot_mm"][2] == top
        assert o["suction"] is not None


@pytest.mark.parametrize("deg", [0, 23, 45, 90, 137, 200, 300])
def test_any_rotation(src_refs, deg):
    blocks = [(k, x, y, a + deg) for k, x, y, a in PICS]
    objs, _ = locate(src_refs, blocks)
    assert sorted(o["cls"] for o in objs) == sorted(k for k, *_ in PICS)


def test_enrolled_refs_from_camera(tmp_path):
    """--enroll 的做法：一張畫面拍下的頂面當參考圖，換位置、角度、光線後還認得。"""
    color, depth, intr = bv.synthetic_frame(CALIB, CFG, PICS, intr=I1280)
    finder = bv.BlockDetector(CFG, CALIB, bv.PictureClassifier(str(tmp_path / "none")))
    # 位置對位置：每個積木取最近的那個頂面存成參考圖
    faces = finder.faces(color, depth, intr)
    for kind, x, y, _ in PICS:
        f = min(faces, key=lambda f: np.hypot(f["rect_mm"][0][0] - x, f["rect_mm"][0][1] - y))
        bv._imwrite(str(tmp_path / "refs" / kind / f"{bv.ITEM_ZH[kind]}_1.png"), f["face"])
    moved = [(k, x, y, a + 57) for k, x, y, a in PICS[::-1]]
    moved = [(k, *PICS[i][1:3], a) for i, (k, _, _, a) in enumerate(moved)]   # 換位置
    objs, _ = locate(str(tmp_path / "refs"), moved, I1280, gain=0.8, noise=5.0, seed=3)
    for kind, x, y, _ in moved:
        assert nearest(objs, x, y)["cls"] == kind


def test_touching_blocks_not_picked(src_refs):
    """兩塊靠在一起：分不開就不撿（標成看不出來）。"""
    objs, _ = locate(src_refs, [("plastic", 170.0, 0.0, 0.0), ("metal", 194.0, 0.0, 0.0)])
    assert len(objs) == 1 and objs[0]["cls"] == "unknown" and objs[0]["conf"] == 0


def test_unclear_picture_low_confidence(src_refs):
    """看不出是什麼的圖（全白）：信心壓在 0.5 以下，不會去撿。"""
    blank = np.full((96, 96, 3), 245, np.uint8)
    objs, _ = locate(src_refs, [(blank, 170.0, 0.0, 0.0)])
    assert len(objs) == 1 and objs[0]["conf"] < 0.5


def test_make_synthetic_cli(tmp_path):
    import subprocess
    subprocess.run([sys.executable, "-m", "eco_robot.vision.blocks", "--make-synthetic", str(tmp_path)], check=True, cwd=ROOT,
                   capture_output=True, env=dict(os.environ, PYTHONUTF8="1"))
    assert (tmp_path / "synthetic_pictures.jpg").exists() and (tmp_path / "refs" / "plastic" / "寶特瓶_src.png").exists()
    live = handeye.load_config()                                      # 命令列用現場的標定、撿取區、bv.SYN_PICTURES
    calib = handeye.load_calib(live["calib"])
    det = bv.BlockDetector(dict(live, block=dict(live["block"], refs=str(tmp_path / "refs"))), calib)
    src = handeye.FrameFolder(str(tmp_path))
    color, depth = src.read()
    objs = handeye.HandEyeLocator(det, calib, live).locate(color, depth, src.intr)
    assert sorted(o["cls"] for o in objs) == sorted(k for k, *_ in bv.SYN_PICTURES)


DATASET = os.path.join(DATASETS, "trash_tw", "images")


@pytest.mark.skipif(not os.path.isdir(DATASET), reason="沒有 datasets/trash_tw")
@pytest.mark.parametrize("intr", [I640, I1280], ids=["640x480", "1280x720"])
def test_printed_photos(tmp_path, intr):
    """eco_robot.vision.pictures 的 13 張實拍照片：參考圖用 --import 的做法，任意角度、變暗加雜訊都認得出物品。"""
    from eco_robot.vision import pictures as mbp
    photos = [(c, i, mbp.square_photo(c, n, 400)) for c, i, n in mbp.PICKS]
    for c, i, img in photos:
        bv._imwrite(str(tmp_path / c / f"{i}_src.png"), bv.ref_from_source(img, CFG["block"]["inset"]))
    spots = [(x, y) for y in (-55, -18, 19, 56) for x in (146, 183, 220, 257)]  # 都在撿取區（黃框）裡；間距 37 mm，轉任何角度都不相碰
    for deg, light in ((0, {}), (40, dict(gain=0.7, noise=8.0)), (75, dict(gain=1.2, noise=4.0))):
        blocks = [(img, x, y, deg + 13 * k) for k, ((_, _, img), (x, y)) in enumerate(zip(photos, spots))]
        objs, _ = locate(str(tmp_path), blocks, intr, **light)
        for (c, i, _), (x, y) in zip(photos, spots):
            o = nearest(objs, x, y)
            assert o["cls"] == c and o["raw"] == i and o["conf"] >= 0.5, (i, o["raw"], o["conf"])
