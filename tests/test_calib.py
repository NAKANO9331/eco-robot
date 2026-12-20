"""vision/calib：穩健加權估計與驗收（docs/標定演算法設計.md 第 4、5 層），只用合成資料。"""
import math

import numpy as np

from eco_robot.vision import selfcal
from eco_robot.vision.calib import estimate, model, verify

N0 = np.array([0.0, 0.0, -1.0])
D0 = 400.0
E1, E2 = selfcal.table_basis(N0)
H = np.array([6.0, -15.0])
U = np.array([math.cos(2.2), math.sin(2.2)])
RM, T0 = model.rot(0.6), np.array([180.0, -20.0])


def scene(seed=1, n=15, outlier=None, noise=0.4, along=False):
    rng = np.random.default_rng(seed)
    arm = rng.uniform([110, -150], [260, 200], (n, 2))
    cs = np.array([90.0, 0.0, -90.0, 0.0] * 8)[:n]
    s = rng.normal(0, 4, n)
    blk = np.array([p + model.rot(math.radians(c)) @ (H + si * U) for p, c, si in zip(arm, cs, s)])
    q = (blk - T0) @ RM
    if outlier is not None:    # 壞點偏 8 mm：預設和那一點的手指方向垂直（沿手指的偏移和「多滑一點」分不出來）
        f = model.rot(math.radians(cs[outlier])) @ U
        d = f if along else np.array([-f[1], f[0]])
        q[outlier] += RM.T @ (8.0 * d)
    cam = q[:, :1] * E1 + q[:, 1:] * E2 - D0 * N0 + rng.normal(0, noise, (n, 3)) * [1, 1, 0]
    return cam, arm, cs, blk


def test_fit_recovers_both_directions_and_offset():
    cam, arm, cs, blk = scene()
    f = estimate.fit((N0, D0), cam, arm, cs, 0.0)
    assert np.abs(f.to_arm(cam) - blk).max() < 1.5
    assert np.linalg.norm(f.h[0] - H) < 1.0 and abs(abs(f.u @ U) - 1) < 1e-2


def test_outlier_is_downweighted_not_dropped():
    """壞點（偏 8 mm）權重降低、列為可疑，不會把標定拉歪；也不是被整個丟掉。"""
    cam, arm, cs, blk = scene(outlier=4)
    f = estimate.fit((N0, D0), cam, arm, cs, 0.0)
    assert f.weights[4] < 0.5 and f.weights[4] > 0
    good = np.arange(15) != 4
    assert np.abs(f.to_arm(cam[good]) - blk[good]).max() < 1.5


def test_offset_along_fingers_becomes_slide():
    """沿手指方向偏 8 mm：物理上就是積木多滑了一點，算進滑動量，不降權、也不影響標定。"""
    cam, arm, cs, blk = scene(outlier=4, along=True)
    f = estimate.fit((N0, D0), cam, arm, cs, 0.0)
    assert f.weights[4] == 1.0
    good = np.arange(15) != 4
    assert np.abs(f.to_arm(cam[good]) - blk[good]).max() < 1.5


def test_predicted_tre_shrinks_with_more_points():
    cam, arm, cs, _ = scene(n=24)
    tgt = cam[:5]
    few = verify.predicted_tre(estimate.fit((N0, D0), cam[:8], arm[:8], cs[:8], 0.0), tgt, [-45, 0, 45])
    many = verify.predicted_tre(estimate.fit((N0, D0), cam, arm, cs, 0.0), tgt, [-45, 0, 45])
    assert (many > 0).all() and np.median(many) < np.median(few)


def test_loo_gives_error_per_point():
    cam, arm, cs, _ = scene()

    def fit_fn(m):
        f = estimate.fit((N0, D0), cam[m], arm[m], cs[m], 0.0)
        return f.R, f.t, f.h[0]
    e = verify.loo(fit_fn, cam, arm, cs)
    assert e.shape == (15,) and np.median(e) < 8.0       # 不扣滑動：含 ±4 mm 的滑動


def _planner():
    from eco_robot.vision import handeye
    from eco_robot.vision.calib import design
    cfg = handeye.load_config()
    R, t = handeye.load_calib(cfg["calib"])
    intr = handeye.Intrinsics.from_dict({"width": 1280, "height": 720, "fx": 655.15, "fy": 654.34, "ppx": 624.31, "ppy": 375.21})
    tgt = [(x, y) for x in range(100, 280, 30) for y in range(-200, 220, 30) if handeye.in_area(cfg["pick_area"], x, y)]
    plane = (np.array([0.0, 0.0, 1.0]) @ R, 0.0)            # 只用來取桌面基底（相機座標的桌面法向量）
    return design.Planner(cfg, (R, t, plane), intr, tgt, [-45, 0, 45]), cfg


def test_planner_candidates_are_reachable_and_initial_points_spread():
    """候選點都在撿取區、離底座 145～245 mm、離停靠點 110 mm 以上；起始 4 點分散（兩兩至少 40 mm）、用到兩種以上的手指方向。"""
    from eco_robot.vision import handeye
    p, cfg = _planner()
    assert p.cands and all(handeye.in_area(cfg["pick_area"], x, y) and 145 <= math.hypot(x, y) <= 245 for x, y, _ in p.cands)
    first = p.initial()
    xy = np.array([q for q, _ in first])
    park = np.array(cfg["park"][:2])
    assert all(math.hypot(x - park[0], y - park[1]) >= 110 for x, y, _ in p.cands)
    assert len(first) == 4 and min(np.linalg.norm(a - b) for i, a in enumerate(xy) for b in xy[i + 1:]) >= 40
    assert len({round(c) % 180 for _, c in first}) >= 2


def test_planner_next_works_with_only_three_points():
    """起始 4 點有一點沒看到（反光）只剩 3 點：還是要選得出下一點、預測誤差是有限的正數（2026-12-19 實機曾算成 0.0）；
    沒看到的那一點附近不再選。"""
    p, cfg = _planner()
    first = p.initial()
    cam, arm, cs, _ = scene(n=3)
    f = estimate.fit((N0, D0), cam, arm, cs, 0.0)
    p.mark_failed(first[3][0])
    pred = p.predicted_p95(f)
    nxt = p.next(f)
    assert nxt is not None and np.isfinite(pred) and pred > 0
    assert math.dist(nxt[0], first[3][0]) >= 50.0
