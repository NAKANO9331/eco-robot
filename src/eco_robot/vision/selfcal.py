"""
手臂自己標定相機（不需要座標紙）
=================================
開始時使用者把一塊積木放在第 1 點的吸盤下，手臂自己下來吸起（吸不起來會多壓一點再試）。
之後手臂吸著這塊積木，放到幾個指定的位置。每放一次手臂就退開，讓相機找出積木頂面的中心。
「放下時手臂的 x, y」和「相機看到的積木中心」一一對應，直接得到相機 → 手臂（吸盤）的轉換。
吸盤本身的偏差（工具偏移、底座不在原點、手臂誤差）都包含在裡面，不用另外量。

1. 桌面：深度找出桌面平面（相機座標）。手臂立在桌上，所以手臂的 z 軸就是桌面的法向量。
2. 水平：把放置點的 (x, y) 和積木中心投影到桌面上的 2D 座標，做 2D 剛體擬合（旋轉＋平移）。
3. 高度：手臂吸著積木懸在已知高度 z 時，相機量積木頂面離桌面多高 h，
   吸盤尖端就在積木頂面，所以手臂座標的桌面高度 z_table = z − h。

    from eco_robot.vision.selfcal import SelfCal
    result = SelfCal(arm, camera, cfg).run()     # arm：WlkataArm；camera：handeye.D405
指令列：scripts/calibration/handeye/self_calib.py
"""
import math

import cv2
import numpy as np

from eco_robot.vision import handeye, table

# 3×3 放置點。(160, 110) 拍照時被停靠位置 (140, 130, 180) 的手臂擋住（2026-12-14 實機），改用 (160, 50)、(210, 110)。
DEFAULT_POINTS = [(160.0, -110.0), (160.0, 0.0), (160.0, 50.0),
                  (200.0, -110.0), (200.0, 0.0), (210.0, 110.0),
                  (240.0, -110.0), (240.0, 0.0), (240.0, 110.0)]


# ============================================================ 數學
def table_basis(n):
    """桌面上兩個互相垂直的方向 e1、e2（e1 × e2 = n）。"""
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = a - (a @ n) * n
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def camera_plane(cloud_cam):
    """相機座標的點雲 → 桌面平面 (n, d)，n 朝相機（d > 0：相機在桌面上方）。"""
    p = cloud_cam[::3, ::3].reshape(-1, 3)
    p = p[np.isfinite(p).all(1) & (p[:, 2] > 150) & (p[:, 2] < 900)]
    plane = table.fit_plane(p, tol=4.0, min_frac=0.25)
    if plane is None:
        return None
    n, d = plane
    return (n, d) if d > 0 else (-n, -d)


def solve_turned(q, arm_xy, cs, sid, slide, max_resid, c_sign=1.0):
    """夾爪轉角不只 ±90°（例如 90、0、-90）時：積木 = 手臂位置 + R(c) (h + 滑動量 × u)，h、u 在夾爪座標。
    只用 ±90° 時手指在桌面上永遠是同一條線，沿那條線的標定誤差會被「滑動」吃掉（2026-12-17 實機：
    垂直方向殘差 0.6 mm，撿取卻偏 20 mm）；手指方向有兩種，兩個方向的誤差都量得到。"""
    N = len(q)
    th = np.radians(c_sign * np.asarray(cs, float))
    Rc = np.stack([np.stack([np.cos(th), -np.sin(th)], -1), np.stack([np.sin(th), np.cos(th)], -1)], 1)   # (N, 2, 2)
    use = np.ones(N, bool)
    ok = {k for k in set(sid) if len(set(np.round(np.asarray(cs)[sid == k], 1))) >= 2}
    if ok:
        use = np.isin(sid, list(ok))
    h = {k: np.zeros(2) for k in set(sid)}
    u, sl = np.array([1.0, 0.0]), np.zeros(N)
    for _ in range(3):
        for _ in range(3000):
            loc = np.array([h[k] for k in sid]) + sl[:, None] * u          # 夾爪座標
            H = np.einsum("nij,nj->ni", Rc, loc)
            qa, aa = q[use], (arm_xy + H)[use]
            qc, ac = qa.mean(0), aa.mean(0)
            U, _, Vt = np.linalg.svd((qa - qc).T @ (aa - ac))
            rot = (U @ Vt).T
            if np.linalg.det(rot) < 0:
                rot = (U @ np.diag([1.0, -1.0]) @ Vt).T
            s = ac - rot @ qc
            f = np.einsum("nji,nj->ni", Rc, q @ rot.T + s - arm_xy)         # 轉回夾爪座標
            h_new = {k: (f[use & (sid == k)] - sl[use & (sid == k), None] * u).mean(0) if (use & (sid == k)).any() else h[k]
                     for k in h}
            if slide:
                r = f - np.array([h_new[k] for k in sid])
                w, V = np.linalg.eigh(r[use].T @ r[use])
                u = V[:, -1]
                sl_new = r @ u
                for k in h:                                   # 每段平均滑動量歸 h
                    m = use & (sid == k)
                    if m.any():
                        sl_new[sid == k] -= sl_new[m].mean()
                done = max(np.abs(h_new[k] - h[k]).max() for k in h) < 1e-7 and np.abs(sl_new - sl).max() < 1e-7
                sl = sl_new
            else:
                done = max(np.abs(h_new[k] - h[k]).max() for k in h) < 1e-7
            h = h_new
            if done:
                break
        loc = np.array([h[k] for k in sid]) + sl[:, None] * u
        resid = np.linalg.norm(q @ rot.T + s - arm_xy - np.einsum("nij,nj->ni", Rc, loc), axis=1)
        if max_resid is None or use.sum() <= 6 or not (resid[use] > max_resid).any():
            break
        use = use & (resid <= max_resid)
    return rot, s, resid, use, {int(k): v for k, v in h.items()}, (u if slide else None), sl


def solve(plane_cam, cam_pts, arm_xy, z_table, max_resid=None, signs=None, segs=None, slide=False, cs=None, c_sign=1.0):
    """桌面平面（相機座標）＋積木中心（相機座標，N×3）＋放下時的手臂 (x, y)（N×2）→ R, t（arm = R @ cam + t）。
    手臂 z ＝ 離桌面的高度 ＋ z_table。max_resid：殘差超過的點剔除後再算一次。
    signs（每點 +1 / -1）：放下時工具轉了 +90° 或 -90°。積木吸在吸盤上不一定在正中間（第一次吸是人工對準，
    2026-12-15 實機偏了 5～10 mm，殘差卻只有 1.7 mm，因為每一點都偏一樣）；轉 180° 後偏移反向，
    所以「積木 = 手臂位置 + sign × h」可以把偏移 h 一起解出來，標定對到的就是吸盤轉軸本身。
    segs（每點一個編號）：重新吸過（人工再對準）偏移就不同，同一段吸著的點共用一個 h；
    只有一種轉向的段解不出 h，那些點不拿來算。回傳 hold = {段: h}。
    slide：夾爪每次夾起，積木會沿著指頭方向滑幾 mm（2026-12-16 實機 13 點：沿手臂 x 滑 ±8 mm，
    其他方向只剩 1.2 mm）。每一點多解一個「沿指頭滑多少」，方向（c = ±90° 時同一條線）也一起解；
    滑動量取平均為 0、和轉向無關的那一組（沿指頭方向的位置靠很多點平均定出來）。
    resid 只算垂直指頭方向的誤差，回傳 slide_dir、slides。
    cs（每點夾爪轉角，度）：轉角不只 ±90° 時用 solve_turned，hold、slide_dir 是夾爪座標（c = 0 時）。"""
    n, d = plane_cam
    e1, e2 = table_basis(n)
    cam_pts, arm_xy = np.asarray(cam_pts, float), np.asarray(arm_xy, float)
    q = np.stack([cam_pts @ e1, cam_pts @ e2], 1)
    N = len(q)
    if cs is not None:
        sid = np.zeros(N, int) if segs is None else np.asarray(segs, int)
        rot, s, resid, use, hold, u, sl = solve_turned(q, arm_xy, cs, sid, slide, max_resid, c_sign)
        R = np.vstack([rot @ np.vstack([e1, e2]), n])
        t = np.array([s[0], s[1], d + z_table])
        return dict(R=R, t=t, resid=resid, used=use, hold={k: v for k, v in hold.items() if k in set(sid[use])},
                    slide_dir=u, slides=sl)
    sg = np.zeros(N) if signs is None else np.asarray(signs, float)
    sid = np.zeros(N, int) if segs is None else np.asarray(segs, int)
    use = np.ones(N, bool)
    if signs is not None:
        ok = {k for k in set(sid) if (sg[sid == k] > 0).any() and (sg[sid == k] < 0).any()}
        if ok:
            use = np.isin(sid, list(ok))
    H = np.zeros((N, 2))                                   # 每一點的 sign × h（slide 時再加滑動）
    u, sl = np.array([1.0, 0.0]), np.zeros(N)
    for _ in range(3):
        for _ in range(100 if signs is None or not slide else 2000):   # 交替：給 h 解旋轉平移，給旋轉平移解 h
            qa, aa = q[use], (arm_xy + H)[use]
            qc, ac = qa.mean(0), aa.mean(0)
            U, _, Vt = np.linalg.svd((qa - qc).T @ (aa - ac))
            rot = (U @ Vt).T
            if np.linalg.det(rot) < 0:                     # 只要旋轉，不要鏡像
                rot = (U @ np.diag([1.0, -1.0]) @ Vt).T
            s = ac - rot @ qc
            if signs is None:
                break
            fit = q @ rot.T + s - arm_xy                   # 應該 = sign × h
            H_new = np.zeros((N, 2))
            for k in set(sid[use]):
                m = use & (sid == k)
                H_new[sid == k] = sg[sid == k, None] * ((sg[m, None] * (fit[m] - sl[m, None] * u)).mean(0))
            if slide:
                r = fit - H_new
                w, V = np.linalg.eigh(r[use].T @ r[use])
                u = V[:, -1]
                sl = r @ u
                B = np.c_[np.ones(N), sg][use]                 # 平均和「跟轉向一起翻」的部分交給 t、h
                sl = sl - np.c_[np.ones(N), sg] @ np.linalg.lstsq(B, sl[use], rcond=None)[0]
                H_new = H_new + sl[:, None] * u
            done = np.abs(H_new - H).max() < 1e-6
            H = H_new
            if done:
                break
        resid = np.linalg.norm(q @ rot.T + s - (arm_xy + H), axis=1)
        if slide:                                          # 不在用的點：只看垂直指頭方向
            e = q @ rot.T + s - arm_xy - (H - sl[:, None] * u)
            resid = np.where(use, resid, np.abs(e @ np.array([-u[1], u[0]])))
        if max_resid is None or use.sum() <= 4 or not (resid[use] > max_resid).any():
            break
        use = use & (resid <= max_resid)
    R = np.vstack([rot @ np.vstack([e1, e2]), n])
    t = np.array([s[0], s[1], d + z_table])
    hold = {int(k): H[(sid == k) & (sg != 0)][0] * sg[(sid == k) & (sg != 0)][0]
            for k in set(sid[use]) if signs is not None and ((sid == k) & (sg != 0)).any()}
    return dict(R=R, t=t, resid=resid, used=use, hold=hold, slide_dir=u if slide else None, slides=sl)


def robust_result(plane, cam_pts, arm_xy, angles, z_table, segs, cfg):
    """新的穩健加權估計（vision/calib.estimate，docs/標定演算法設計.md 第 4 層），整理成和 solve 一樣的欄位。
    2026-12-18 離線比較（eval/frozen/frozen_calib_v1.txt）：合成 200 次最差 10% 的撿取誤差 2.45 → 2.31 mm、
    實測 15 點留一法中位數 3.20 → 2.84 mm，預測誤差／實際 0.92。"""
    from eco_robot.vision.calib import estimate
    f = estimate.fit(plane, cam_pts, arm_xy, angles, z_table, segs=segs, cfg=cfg)
    weak = (cfg or {}).get("calib_fit", {}).get("weak_weight", estimate.DEFAULTS["weak_weight"])
    return dict(R=f.R, t=f.t, resid=f.resid, used=f.weights >= weak, hold=f.h, slide_dir=f.u, slides=f.slides,
                weights=f.weights, fit=f)


# ============================================================ 找積木
class BlockFinder:
    """相機座標裡找積木：頂面中心（放在桌上時）或頂面高度（吸在吸盤上時）。
    color=None：紅綠藍都算（吸起來後用 held_top 認出顏色，再鎖定那個顏色）。"""

    def __init__(self, cfg, color=None):
        self.last_px = None
        self.cfg, self.color = cfg, color
        self.det = handeye.ColorDetector(cfg)
        self.bh = cfg.get("block_height_mm", 20.0)
        self.size = cfg.get("block_size_mm", 25.0)

    def blobs(self, bgr):
        return [d for d in self.det.predict(bgr) if self.color is None or d.raw == self.color]

    def on_table(self, bgr, depth_m, intr, plane):
        """桌上的積木 → [(頂面中心相機座標, 量到的頂面高度 mm)]。高出桌面的區域用來確認是一塊積木；\n        中心用彩色遮罩投到頂面高度（block_height_mm）算，不用深度點（見 table.cast）。"""
        cloud = intr.cloud_mm(depth_m)
        H = table.height(plane, cloud)
        lab = handeye.HandEyeLocator.raised(H, self.cfg["min_height_mm"], 3.5 * self.bh)
        out = []
        for d in self.blobs(bgr):
            m = handeye.HandEyeLocator.whole_object(d.mask, lab) & np.isfinite(H)
            h = H[m]
            if (h > self.bh * 0.5).sum() < 10:
                continue
            h_top = float(np.percentile(h[h > self.bh * 0.5], 80))
            if abs(h_top - self.bh) > 7.0:                  # 不是單獨一塊放在桌上的積木
                continue
            if not self.on_floor(m, H):
                continue
            top = table.cast(plane, intr.rays(d.mask), self.bh)  # 彩色遮罩投到積木頂面（高度已知），見 table.cast
            out.append((table.side_corrected(plane, intr, top, self.bh, self.size), h_top))  # 扣掉側面偏差
        return out

    @staticmethod
    def on_floor(mask, H, inner=5, outer=20, tol_mm=4.0, min_frac=0.5):
        """色塊周圍一圈（離邊緣 inner～outer 像素）有一半以上是桌面高度 → 真的放在桌上。
        從正上方拍看不到積木側面，不能用色塊最低點判斷；改看周圍：
        筆電螢幕邊框是青色、高度也像積木，但周圍是鍵盤或地板（2026-12-15 實機，只有 17% 是桌面）。"""
        m = mask.astype(np.uint8)
        big = cv2.dilate(m, np.ones((2 * outer + 1,) * 2, np.uint8)).astype(bool)
        near = cv2.dilate(m, np.ones((2 * inner + 1,) * 2, np.uint8)).astype(bool)
        ring = big & ~near & np.isfinite(H)
        return ring.sum() >= 50 and float((np.abs(H[ring]) < tol_mm).mean()) >= min_frac

    def held_top(self, bgr, depth_m, intr, plane, max_h=None, min_top=None, grounded=None, near=None, floor=False):
        """吸在吸盤上的積木 → (頂面離桌面多高 mm, 顏色)；看不到懸空的積木 → None。
        有顏色的點可能混到手臂、吸盤或深度雜訊（實機曾量成 80 mm），所以不直接取最高：
        找「一塊積木高」的範圍內點最多的那一段（積木本身），取那一段的 95 百分位當頂面。
        max_h：高過這個的點不算（手臂本體）。min_top：頂面低於這個就不算（預設：要明顯高過放在桌上的積木）。
        實機上吸盤旁的雜訊會讓量到的高度偏高好幾 mm，所以要判斷吸起來，最好拿吸之前／吸之後兩張比差值（見 SelfCal.grab）。
        grounded：只認底部貼著桌面（最低 5% 的點低於這個高度）的色塊——手臂底座的綠色電源燈離桌面約 30 mm，會被當成藍色積木（2026-12-15 實機）。
        near：(x, y, r) 只認畫面中心離 (x, y) 不到 r 像素的色塊。最後選到的色塊中心存在 self.last_px。
        floor：只認周圍是桌面的色塊（見 on_floor）——相機從正上方拍時看不到側面，grounded 不可靠；
        積木被擋住時，筆電螢幕的青色邊框曾被當成積木（2026-12-15 實機）。"""
        cloud = intr.cloud_mm(depth_m)
        H = table.height(plane, cloud)
        cap = np.inf if max_h is None else max_h
        min_top = self.bh + 5.0 if min_top is None else min_top
        best = None
        for d in self.blobs(bgr):
            ys, xs = np.nonzero(d.mask)
            if not len(xs):
                continue
            c = (float(np.median(xs)), float(np.median(ys)))
            if near is not None and np.hypot(c[0] - near[0], c[1] - near[1]) > near[2]:
                continue
            h = np.sort(H[d.mask & np.isfinite(H)])
            if grounded is not None and (len(h) < 20 or np.percentile(h, 5) > grounded):
                continue
            if floor and not self.on_floor(d.mask, H):
                continue
            h = h[(h > 3.0) & (h < cap)]
            if len(h) < 20:
                continue
            end = np.searchsorted(h, h + self.bh + 2.0)       # 每個點往上一塊積木高的範圍
            i = int(np.argmax(end - np.arange(len(h))))
            band = h[i:end[i]]
            top = float(np.percentile(band, 95))
            if len(band) < 20 or top < min_top:
                continue
            if best is None or len(band) > best[2]:
                best = (top, d.raw, len(band), c)
        self.last_px = None if best is None else best[3]
        return None if best is None else best[:2]


# ============================================================ 流程
class SelfCal:
    """arm：WlkataArm（或相同介面的假手臂）；cam：read_avg(n) → (bgr, depth_m)，有 intr。
    ask(訊息)：等使用者處理（預設 input）；log：輸出訊息。"""

    def __init__(self, arm, cam, cfg, color=None, points=None, ask=input, log=print, guess=None,
                 hover_gap=15.0, release_gap=0.0, avg=5, approach_gap=10.0, z_tol=3.0, save_dir=None, tries=3, turn=90.0,
                 active=False):
        self.arm, self.cam, self.cfg = arm, cam, cfg
        self.find = BlockFinder(cfg, color)
        self.points = list(points or [tuple(p) for p in cfg.get("selfcal_points", DEFAULT_POINTS)])
        self.ask, self.log = ask, log
        self.guess = guess                     # 舊標定 (R, t)：放好後有好幾塊同色時，用來挑最接近的那塊
        self.hover_gap, self.release_gap, self.avg = hover_gap, release_gap, avg
        self.approach_gap = approach_gap       # 第一次吸：先停在積木頂面上方這麼高，讓使用者對準
        self.z_tol = z_tol                     # 相機量到的桌面高度和設定檔差超過這麼多就不採用（吸得起來＝設定檔差不到 1～2 mm）
        self.save_dir = save_dir               # 每張拍到的畫面存這裡（追查用）
        self.tries = tries                     # 沒吸起來時請使用者重新對準、同一高度再試幾次
        self.active = active                   # 主動選點（vision/calib/design，夾爪）：不用固定的 selfcal_points
        self.planner = None
        self.rough = None                      # 粗估的標定（主動選點用上一次的標定）
        self.fit_now = None                    # 主動選點：目前量到的點估出來的標定
        self.turn = turn                       # 每一點交替把工具轉 +turn / -turn 度（相差 180°）再放，解出積木吸偏的量；0 = 不轉
        self.c0 = float(cfg.get("orientation", {}).get("c", 0.0))
        # 夾爪：每一點依序轉 selfcal_angles 的角度放下（例如 90、0、-90、0），手指方向有兩種，解得出兩個方向
        self.angles = [float(v) for v in cfg.get("selfcal_angles", [])] if self.gripper_cfg(cfg) and turn else []
        self.c = None                          # 目前工具轉角（None = 設定檔的預設）
        self.gripper = cfg.get("effector", "pump") == "gripper"
        self.tool = "夾爪" if self.gripper else "吸盤"
        self.z_approach = None
        self.bh = cfg.get("block_height_mm", 20.0)
        self.z_pick = None

    def shot(self, tag="table"):
        bgr, depth = self.cam.read_avg(self.avg)
        if self.save_dir is not None:
            self.save_dir.mkdir(parents=True, exist_ok=True)
            cv2.imencode(".png", bgr)[1].tofile(self.save_dir / f"{tag}.png")   # cv2.imwrite 不支援中文路徑
            np.save(self.save_dir / f"{tag}_depth.npy", depth)
        return bgr, depth, self.cam.intr

    def expected(self, x, y):
        """放下後積木大概在哪：夾爪的話是指令加上轉過的指尖偏移（gripper.tcp_offset）。"""
        if not self.gripper:
            return np.array([x, y], float)
        g = self.cfg.get("gripper", {})
        a = math.radians(g.get("c_sign", 1.0) * ((self.c if self.c is not None else self.c0) - self.c0))
        h = np.asarray(g.get("tcp_offset", [0.0, 0.0]), float)
        return np.array([x, y]) + np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) @ h

    def pick_nearest(self, found, xy, max_mm=None):
        """相機找到的積木裡，離這一點最近的那塊。有粗估的標定（guess，或主動選點用的上一次標定）時，
        離這一點超過 max_mm 的不算：2026-12-19 實機夾爪沒把積木夾回來、空手去下一點，
        卻把留在上一點的積木當成這一點量到的，標定整個錯掉。"""
        if self.fit_now is not None:                       # 已經量了幾點：用目前的估計預測，比上一次的標定準（相機動過時差 2～5 cm）
            R, t, lim = self.fit_now.R, self.fit_now.t, 30.0
        else:
            guess = self.guess if self.guess is not None else self.rough
            if guess is None:
                return found[0] if found else None
            (R, t), lim = guess, 80.0
        max_mm = lim if max_mm is None else max_mm
        d = [np.hypot(*((R @ f[0] + t)[:2] - xy)) for f in found]
        if not d or min(d) > max_mm:
            return None
        return found[int(np.argmin(d))]

    def move(self, x, y, z, motion=1):
        """所有動作都經過這裡：不准低於吸取高度（吸盤剛碰到積木頂面），絕不往桌面下壓。"""
        if z < self.z_pick - 1e-6:
            raise RuntimeError(f"安全檢查：z = {z:.1f} 低於吸取高度 {self.z_pick:.1f}，不執行")
        if motion == 0 and abs(z - self.cfg["transit_z"]) < 1e-6 and hasattr(self.arm, "travel"):
            self.arm.travel(x, y, c=self.c)                 # 換點：先縮回再伸出（見 WlkataArm.travel）
            return
        self.arm.move_to(x, y, z, motion=motion, c=self.c)

    @staticmethod
    def gripper_cfg(cfg):
        return cfg.get("effector", "pump") == "gripper"

    def angle(self, i):
        """第 i 點（從 1 起）放下時的工具轉角（相對 c0）。"""
        if self.angles:
            return self.angles[(i - 1) % len(self.angles)]
        return self.sign(i) * self.turn

    def sign(self, i):
        """第 i 點（從 1 起）放下時工具轉 +turn（回傳 +1）還是 -turn（-1）；不轉回傳 0。"""
        return 0 if not self.turn else (1 if i % 2 else -1)

    def turn_to(self, i):
        self.c = None if not self.turn else self.c0 + self.angle(i)

    def grab(self, x, y, plane):
        """使用者把積木放在 (x, y) 吸盤正下方的桌上，手臂下到吸取高度吸起（只試一次、不多壓），
        懸空讓相機確認吸起來，並量積木離桌面多高 → 回傳量到的手臂座標桌面高度（只用來檢查、存檔）。"""
        arm, tz = self.arm, self.cfg["transit_z"]
        arm.ee_off()                                        # 氣泵關／夾爪張開
        self.move(x, y, tz, motion=0)
        self.ask(f"把一塊積木（紅、綠、藍都可以，頂面朝上）放在{self.tool}正下方的桌面上，手拿開後按 Enter")
        if self.gripper:
            return self.grab_gripper(x, y, plane)
        cap = self.hover_gap + 2 * self.bh + 15.0
        zc = self.z_pick + self.hover_gap
        for k in range(1, self.tries + 1):
            # 沒吸起來就重新對準、在「同一個高度」再試：吸盤落在積木邊緣會漏氣（2026-12-15 地毯上實機），絕不往下壓
            self.move(x, y, self.z_approach)
            if self.gripper:
                self.ask(f"夾爪指尖停在積木上方約 {self.approach_gap:.0f} mm：從正上方看，把積木推到兩根指尖正中間，"
                         "積木的邊和指尖平行、放平（指尖下去時不能碰到積木頂面），手拿開後按 Enter")
            else:
                self.ask(f"吸盤停在積木上方約 {self.approach_gap:.0f} mm：從正上方看，把積木推到吸盤正下方"
                         "（吸盤落在頂面正中間、積木放平），手拿開後按 Enter")
            before = self.find.held_top(*self.shot(f"before{k}"), plane, max_h=cap, min_top=0.0, grounded=8.0)
            px = self.find.last_px
            if before is None:
                raise RuntimeError(f"相機看不到{self.tool}下的積木（手臂還沒往下）：確認積木在畫面裡、沒被手臂擋住")
            self.find.color = before[1]
            self.move(x, y, self.z_pick)
            arm.grip()
            self.move(x, y, zc)
            arm.hold(0.5)
            after = self.find.held_top(*self.shot(f"hover{k}"), plane, max_h=cap, min_top=0.0,
                                       near=(px[0], px[1], 80.0))
            rise = None if after is None else after[0] - before[0]
            self.log(f"  積木頂面：吸之前 {before[0]:.1f} mm，抬起後 "
                     f"{'看不到' if after is None else f'{after[0]:.1f} mm（升高 {rise:.1f}）'}")
            if rise is not None and rise >= 4.0:            # 實機量到的升高偏低（抬 15 mm 只量到 6～11），沒吸起來時約 0
                h = self.bh + rise                          # 放在桌上時頂面 = 一塊積木高；偏差兩張相減抵掉
                return zc - h, h                            # 吸盤尖端在積木頂面
            arm.release()
            self.log(f"  第 {k} 次沒拿起來（同一個高度再試，不往下壓）")
        self.move(x, y, tz)
        raise RuntimeError(f"試了 {self.tries} 次積木都沒有被吸起來：手臂不會再往下壓。確認積木對準吸盤中心、相機看得到這一點；"
                           "若吸盤根本碰不到積木，把 config/handeye.json 的 z_table 調低 1～2 mm 再跑")

    def grab_gripper(self, x, y, plane):
        """夾爪的第一次夾：相機在手臂後方時，夾爪停在積木上方會擋住積木（2026-12-15 實機），
        所以改成手臂停靠時拍：先確認桌上的積木（認顏色），夾起後再停靠拍一次，確認原位置已經沒有積木。
        夾爪夾的是側面，量不出指尖和桌面的關係，桌面高度用設定檔。回傳 (設定檔桌面高度, 積木高)。"""
        arm, tz = self.arm, self.cfg["transit_z"]
        for k in range(1, self.tries + 1):
            arm.park()
            arm.hold(0.5)
            frame = self.shot(f"before{k}")
            top = self.find.held_top(*frame, plane, max_h=2 * self.bh, min_top=0.0, floor=True)
            seen = self.find.on_table(*frame, plane)
            if top is None or not seen:
                raise RuntimeError("手臂停靠時相機看不到桌上的積木：確認積木在畫面裡、人離開畫面")
            self.find.color = top[1]
            cam_pt = seen[0][0]
            self.move(x, y, tz, motion=0)
            arm.open()
            self.move(x, y, self.z_approach)
            self.ask(f"夾爪指尖停在積木上方約 {self.approach_gap:.0f} mm：從正上方看，把積木推到兩根指尖正中間，"
                     "積木的邊和指尖平行、放平（指尖下去時不能碰到積木頂面），手拿開、人離開相機畫面後按 Enter")
            self.move(x, y, self.z_pick)
            arm.grip()
            self.move(x, y, tz)
            if self.picked_up(f"grab{k}_picked", cam_pt, plane):
                self.log(f"  夾起來了（{self.find.color}色積木）")
                return self.cfg["z_table"], self.bh
            arm.release()
            self.log(f"  第 {k} 次沒夾起來（同一個高度再試，不往下壓）")
            self.move(x, y, tz, motion=0)
            self.ask("積木還在桌上：把它放回夾爪正下方，手拿開後按 Enter")
        raise RuntimeError(f"試了 {self.tries} 次積木都沒有夾起來：手臂不會再往下壓。確認積木在兩根指尖正中間、邊和指尖平行")

    def place_and_look(self, x, y, tag, plane):
        """吸著的積木在 (x, y) 放下（貼地、吹氣），手臂收回拍照 → 積木頂面中心（相機座標）或 None。"""
        arm, tz = self.arm, self.cfg["transit_z"]
        self.move(x, y, tz, motion=0)
        self.move(x, y, self.z_pick + self.release_gap)
        arm.release()
        self.move(x, y, tz)
        arm.park()
        arm.hold(0.5)
        f = self.pick_nearest(self.find.on_table(*self.shot(tag), plane), np.array([x, y]))
        return None if f is None else f[0]

    def repick(self, x, y, cam_pt, tag, plane):
        """在 (x, y) 吸回積木（吸取高度，不多壓）；拍照確認原位置已經沒有積木。"""
        arm, tz = self.arm, self.cfg["transit_z"]
        self.move(x, y, tz, motion=0)
        arm.open()
        self.move(x, y, self.z_pick)
        arm.grip()
        self.move(x, y, tz)
        return self.picked_up(tag, cam_pt, plane)

    def center(self, x, y, plane, max_off=15.0):
        """讓積木吸在吸盤轉軸正中間：同一點先轉 +turn 放、再轉 -turn 放，兩次位置差的一半就是吸偏的量 h
        （只用兩張照片的差和標定的旋轉，不靠標定的平移）。積木現在在 (x, y) - h，到那裡重新吸。
        吸偏 10 mm 時積木是斜掛著的，放下會歪、量到的位置亂跳（2026-12-15 實機殘差 6～33 mm）。回傳 h。"""
        R = self.guess[0]
        obs = {}
        for sg in (1, -1):
            self.c = self.c0 + sg * self.turn
            obs[sg] = self.place_and_look(x, y, f"center{sg:+d}", plane)
            if obs[sg] is None:
                raise RuntimeError("置中時相機找不到放下的積木：確認這一點在畫面裡、沒被擋住")
            if sg == 1 and not self.repick(x, y, obs[sg], "center_repick", plane):
                raise RuntimeError("置中時吸回失敗：重新跑一次，第一次對準時讓吸盤整個落在積木頂面上")
        h = (R @ (np.asarray(obs[1]) - np.asarray(obs[-1])))[:2] / 2.0
        if np.hypot(*h) > max_off:
            raise RuntimeError(f"量到積木吸偏 {np.hypot(*h):.1f} mm，太多了，不像吸偏：停止")
        self.log(f"  積木吸偏吸盤轉軸 ({h[0]:+.1f}, {h[1]:+.1f}) mm → 到積木正中間重新吸")
        if not self.repick(x - h[0], y - h[1], obs[-1], "center_regrab", plane):
            raise RuntimeError("置中後重新吸失敗：重新跑一次")
        return h

    def picked_up(self, i, cam_pt, plane):
        """吸回之後：手臂停靠時拍一張，原位置附近（相機座標 40 mm 內）不再有積木才算吸起來。
        原本只看 15 mm：2026-12-19 實機夾爪沒夾到、把積木推開約 2 cm，卻被當成夾起來了。"""
        self.arm.park()
        self.arm.hold(0.5)
        left = self.find.on_table(*self.shot(i if isinstance(i, str) else f"p{i}_picked"), plane)
        return not any(np.linalg.norm(np.asarray(g[0]) - np.asarray(cam_pt)) < 40.0 for g in left)

    def _plan(self, intr, plane):
        """主動選點：起始幾點用上一次的標定粗估（看得到、雜訊大小），之後每量一點再選下一點。"""
        from eco_robot.vision import handeye
        from eco_robot.vision.calib import design
        R, t = self.guess if self.guess is not None else handeye.load_calib(self.cfg["calib"])
        self.rough = (R, t)                                   # 粗估：用來確認相機找到的是這一點的積木（pick_nearest）
        self.planner = design.Planner(self.cfg, (R, t, plane), intr, design.targets(self.cfg), design.GRASP)
        first = self.planner.initial()
        self.points = [tuple(xy) for xy, _ in first]
        self.angles = [float(c) for _, c in first]
        self.log("主動選點：先量 %d 點 %s，之後每量一點再選下一點，預測撿取誤差夠小就停（最多 %d 點）"
                 % (len(first), ", ".join("(%.0f, %.0f)" % p for p in self.points), self.planner.c["max_points"]))

    def _plan_next(self, plane, cam_pts, arm_xy, angles, segs):
        from eco_robot.vision.calib import estimate
        if len(cam_pts) < 3:
            self.log("  量到的點太少，沒辦法選下一點")
            return
        fit = estimate.fit(plane, cam_pts, arm_xy, angles, self.cfg["z_table"], segs=segs, cfg=self.cfg)
        if len(cam_pts) >= 4:
            self.fit_now = fit
        nxt = self.planner.next(fit)
        now = self.planner.history[-1]
        if nxt is None:
            self.log(f"  預測撿取誤差 95% 在 {now:.1f} mm 內，停止（共 {len(self.points)} 點）")
            return
        (x, y), c = nxt
        self.points.append((x, y))
        self.angles.append(float(c))
        self.log(f"  預測撿取誤差 95% 在 {now:.1f} mm 內；下一點 ({x:.0f}, {y:.0f})、夾爪 {c:+.0f}°")

    def run(self):
        arm, tz = self.arm, self.cfg["transit_z"]
        zg = self.cfg["z_table"]
        if self.gripper:                                    # 夾爪：指尖停在離桌面 grip_h（積木下半段）
            self.z_pick = zg + self.cfg["gripper"]["grip_h"]
        else:                                               # 吸盤：和平常撿積木一樣的下降高度
            self.z_pick = zg + self.bh + self.cfg.get("z_press_offset", -1.0)
        self.z_approach = zg + self.bh + self.approach_gap  # 讓使用者對準時：工具尖端在積木頂面上方 approach_gap

        arm.home()
        arm.park()
        bgr, depth, intr = self.shot()
        plane = camera_plane(intr.cloud_mm(depth))
        if plane is None:
            raise RuntimeError("相機找不到桌面：確認桌面在畫面中、深度正常")
        self.log(f"桌面平面：法向量 {np.round(plane[0], 3)}，相機離桌面 {plane[1]:.0f} mm")
        if self.find.on_table(bgr, depth, intr, plane):
            what = f"{self.find.color}色" if self.find.color else ""
            self.ask(f"桌上還有{what}積木：請全部拿走，留一塊在手上，按 Enter")

        if self.active and self.gripper and self.angles:
            self._plan(intr, plane)

        # 1. 使用者把積木放在第 1 點吸盤正下方，手臂下來吸起 → 懸空量高度（只檢查，不拿來決定下降高度）
        x0, y0 = self.points[0]
        self.turn_to(1)
        zt, h = self.grab(x0, y0, plane)
        if self.gripper:                                    # 夾爪夾的是側面，量不出指尖和桌面的關係：用設定檔
            self.log(f"拿起的積木頂面離桌面 {h:.1f} mm；積木顏色 {self.find.color}；桌面高度用設定檔 {zg:.1f}")
            zt = zg
        else:
            self.log(f"吸著的積木頂面離桌面 {h:.1f} mm → 量到手臂座標的桌面高度 {zt:.1f} mm"
                     f"（設定檔 {zg:.1f}）；積木顏色 {self.find.color}")
        if abs(zt - zg) > self.z_tol:
            self.log(f"  量到的桌面高度和設定檔差 {zt - zg:+.1f} mm，超過 {self.z_tol:.0f} mm：不採用，保留設定檔的 {zg:.1f}")
            zt = zg
        if self.turn and self.guess is not None:
            self.center(x0, y0, plane)                      # 自動置中：之後不用靠人工對準

        # 2. 逐點放下、相機找、再吸回來。放下／吸回的高度都以「剛才吸得起來的高度」為準，不再往下
        cam_pts, arm_xy, signs, segs, seg, angles = [], [], [], [], 0, []
        for i, (x, y) in enumerate(self.points, 1):
            self.turn_to(i)                                 # 吸著積木在高處轉：這一點用 +turn 或 -turn 放
            self.move(x, y, tz, motion=0)
            self.move(x, y, self.z_pick + self.release_gap)   # 降回拿起時的高度：積木剛好貼地再放（懸空吹氣會翻滾，2026-12-14 實機）
            arm.release()
            self.move(x, y, tz)
            arm.park()
            arm.hold(0.5)
            f = self.pick_nearest(self.find.on_table(*self.shot(f"p{i}"), plane), self.expected(x, y))
            if f is None:
                self.log(f"  第 {i} 點 ({x:.0f}, {y:.0f})：相機找不到積木，跳過")
                if self.planner is not None:
                    self.planner.mark_failed((x, y))         # 反光、被擋的地方：附近不再選
                    if i == len(self.points):                # 最後一點沒量到也要選下一點（2026-12-19 實機曾因此停在 3 點）
                        self._plan_next(plane, cam_pts, arm_xy, angles, segs)
                if i < len(self.points):
                    self.grab(x, y, plane)                  # 請使用者把積木放回這一點的吸盤下，重新吸起
                    seg += 1                                # 重新吸：積木吸偏的量不一樣了
                continue
            cam_pts.append(f[0])
            arm_xy.append((x, y))
            signs.append(self.sign(i))
            angles.append(self.angle(i))                    # 相對 c0（和 gripper.tcp_offset 同一個座標）
            segs.append(seg)
            self.log(f"  第 {i} 點 ({x:.0f}, {y:.0f})：積木頂面離桌面 {f[1]:.1f} mm")
            if self.planner is not None and i == len(self.points):
                self._plan_next(plane, cam_pts, arm_xy, angles, segs)
            if i == len(self.points):
                break
            self.move(x, y, tz, motion=0)                   # 拿回來：同一個指令位置，工具就在積木正上方
            arm.open()
            self.move(x, y, self.z_pick)
            arm.grip()
            self.move(x, y, tz)
            if not self.picked_up(i, f[0], plane):          # 沒吸回來：下一點放下的就不是這塊，對應會錯
                self.log(f"  第 {i} 點拿回時沒拿起來，請重新對準")
                arm.ee_off()
                self.grab(x, y, plane)
                seg += 1
        self.c = None
        arm.park()
        if len(cam_pts) < 4:
            raise RuntimeError(f"只量到 {len(cam_pts)} 點，至少要 4 點")
        if self.gripper and self.angles and self.cfg.get("calib_fit", {}).get("method", "robust") == "robust":
            res = robust_result(plane, cam_pts, arm_xy, angles, zt, segs, self.cfg)
            for n in res["fit"].notes:
                self.log("  " + n)
        else:
            res = solve(plane, cam_pts, arm_xy, zt, max_resid=6.0,
                        signs=signs if self.turn else None, segs=segs if self.turn else None,
                        slide=self.gripper and self.turn, cs=angles if self.angles else None,
                        c_sign=float(self.cfg.get("gripper", {}).get("c_sign", 1.0)))
        res.update(z_table=zt, plane=plane, cam_pts=np.array(cam_pts), arm_xy=np.array(arm_xy), angles=np.array(angles or [0.0] * len(cam_pts)))
        r = res["resid"][res["used"]]
        self.log(f"標定完成：用了 {res['used'].sum()}/{len(cam_pts)} 點，殘差中位數 {np.median(r):.1f} mm、最大 {r.max():.1f} mm")
        for k, hk in res["hold"].items():
            self.log(f"  第 {k + 1} 次吸起時積木偏離吸盤轉軸 ({hk[0]:+.1f}, {hk[1]:+.1f}) mm（已從標定中扣掉）")
        return res
