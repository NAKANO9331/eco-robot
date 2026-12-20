"""
語音指令伺服程式：接收語音系統確認過的指令，用辨識結果決定要撿哪些物體
==========================================================================================
語音端（eco_robot/voice/arm_link.py）用子程序啟動本程式，以 stdin / stdout 一行一個 JSON 溝通：

  語音端 → 本程式（指令，格式同 eco_robot/voice/commands.py）
    {"intent": "pick_and_place", "classes": ["plastic"], "quantity": 2 | "all", ...}
    {"intent": "scan", "id": 3}        掃描桌面，回 {"id": 3, "reply": "scan", "objects": [...]}
    {"intent": "stop"} / {"intent": "pause"} / {"intent": "resume"} / {"intent": "go_home"}
  本程式 → 語音端（事件）
    {"event": "ready", ...}  {"event": "picking", ...}  {"event": "placed", ...}
    {"event": "done", "reason": "done|clear|stuck|stopped|camera_moved|error", "picked": {...}, "left": n}
    {"event": "busy"} {"event": "paused"} {"event": "resumed"} {"event": "stopped"} {"event": "home"}

stdout 只放上面的 JSON；手臂指令與其他訊息都印到 stderr（終端看得到）。

桌面來源（--scene）：
  handeye  ★實機：D405＋自我標定（vision/handeye.py），--detector color（五色積木，預設）、block（貼圖片的積木，vision/blocks.py）或 yolo（垃圾分類）
  photos   拿 assets/demo_photos 的實拍照片跑辨識模型，物體放到撿取區的假座標（不需相機）
  sim      假的桌面（--objects 指定），不需模型（測語音流程最快）
手臂一律用 WLKATA Mirobot＋夾爪（arm/wlkata.py，設定在 config/handeye.json）；sim、photos 一律乾跑。
--source 資料夾：handeye 改用離線影像。--dry：手臂不連線，只印指令。

    python -m eco_robot.arm.server --scene sim --dry          # 手動測試：輸入一行 JSON，例如
    {"intent": "pick_and_place", "classes": ["plastic"], "quantity": "all"}
"""
import argparse
import json
import math
import os
import random
import sys
import threading
import time

from eco_robot.paths import OUT, ROOT

PROTO = sys.stdout          # 協定專用；其他 print 一律改到 stderr
sys.stdout = sys.stderr
for s in (PROTO, sys.stderr):
    try:
        s.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

from eco_robot.arm.wlkata import Unsafe  # noqa: E402

M2CM = 100.0
PICKABLE = ["paper", "paper_container", "plastic", "metal", "glass"]   # 手臂撿的類別：5 類可回收物（同 voice/commands.py）
CLASS_ZH = {"paper": "紙類", "paper_container": "紙容器", "plastic": "塑膠類", "metal": "金屬類",
            "glass": "玻璃類", "general": "一般垃圾", "food_waste": "廚餘"}
_lock = threading.Lock()


def _plain(o):
    """numpy 數值（辨識與 3D 定位的輸出）→ 一般 Python 數值。"""
    return o.item() if hasattr(o, "item") else o.tolist() if hasattr(o, "tolist") else str(o)


def emit(**kw):
    with _lock:
        PROTO.write(json.dumps(kw, ensure_ascii=False, default=_plain) + "\n")
        PROTO.flush()


class ArmError(Exception):
    """這一個物體撿不了（到不了、放置格滿了）：換下一個，最後回報。"""


class Aborted(Exception):
    pass


class CameraMoved(Exception):
    """相機畫面和標定時不一樣（被碰動）：標定不準，不撿。"""


class Control:
    def __init__(self):
        self.abort = threading.Event()
        self.go = threading.Event()
        self.go.set()

    def checkpoint(self):
        """每個動作之間呼叫：要停就丟 Aborted，暫停中就等。"""
        while True:
            if self.abort.is_set():
                raise Aborted()
            if self.go.wait(0.05):
                return


# ============================================================ 手臂
class WlkataDriver:
    """arm/wlkata.py（Hand-eye 實機：WLKATA Mirobot 直角座標，mm）。放置點在 config/handeye.json 的 drop_zones。"""
    name = "wlkata"

    def __init__(self, ctl, a, cfg):
        from eco_robot.arm.wlkata import WlkataArm
        self.cfg, self.placed = cfg, []
        self.arm = WlkataArm(cfg, a.port, dry_run=a.dry, checkpoint=ctl.checkpoint, dry_sleep=a.dry_sleep)
        self.allowed = [c for c in PICKABLE if c in cfg["drop_zones"]]
        self.plan_once = cfg.get("sort_plan", "once") == "once"   # 看一次桌面，記下全部位置再連續撿

    def start(self):
        self.arm.home()
        self.arm.park()

    def target(self, o):
        if o.get("suction") is None or o.get("robot_mm") is None or o["cls"] not in self.cfg["drop_zones"]:
            return None
        return tuple(o["robot_mm"])

    def drop_for(self, cls, occupied=()):
        """這一類的放置點：drop_cells 依序找還空著的格子（相機看到格子裡有積木，或這次乾跑放過）；
        沒有 drop_cells 就用 drop_zones。都滿了丟 ArmError（換下一個物體，最後回報撿不完）。"""
        z = self.cfg["drop_zones"][cls][2]
        cells = self.cfg.get("drop_cells", {}).get(cls) or [self.cfg["drop_zones"][cls][:2]]
        taken = [tuple(p[:2]) for p in occupied] + self.placed
        for x, y in cells:
            if all(math.dist((x, y), p) > 15.0 for p in taken):
                return (x, y, z)
        raise ArmError(f"{cls} 的放置格都滿了")

    def aim(self, drop):
        """放置格（相機算的格子中心）→ 手臂實際要放的點、對齊角度，和用了多少補償。
        2026-12-20 實機：放下的積木每格固定偏一個方向（右邊格子 x +6～8 mm、左邊紙類格 -5 mm，角度多 +10°），
        在夾爪座標裡方向不固定 → 是那個位置的手臂／相機偏差，不是積木在指間滑。drop_correction 由
        scripts/calibration/handeye/drop_correction.py 從 out/drop_log.jsonl 算出；沒量過的格子不補（放過一次就有記錄）。"""
        corr = self.cfg.get("drop_correction") or {}
        cells = corr.get("cells", [])
        gy = self.cfg.get("drop_yaw")
        yaw = corr.get("yaw", 0.0)
        use = [e for e in cells if math.dist(e[:2], drop[:2]) < 5.0]     # 只用這一格自己量到的（隔壁欄可能差很多：金屬 +0.5、紙類 -5 mm）
        dx = sum(e[2] for e in use) / len(use) if use else 0.0
        dy = sum(e[3] for e in use) / len(use) if use else 0.0
        aimed = (drop[0] - dx, drop[1] - dy, drop[2])
        return aimed, (None if gy is None else gy - yaw), (dx, dy, yaw if gy is not None else 0.0)

    def pick_place(self, o, t):
        drop = self.drop_for(o["cls"], getattr(self, "occupied", ()))
        aimed, dyaw, self.last_corr = self.aim(drop)
        self.watch_drop = [drop[:2]]                       # 放完要確認這格：拍照時不能擋住
        try:
            self.arm.pick_and_place(t, aimed, yaw=o.get("yaw_deg"), then=self.look, drop_yaw=dyaw)
        except Unsafe as e:                                # 安全檢查擋下（還沒動）：當成到不了
            raise ArmError(str(e)) from e
        self.last_drop = drop
        self.placed.append(drop[:2])                       # 這一輪放過的格子：不再放第二塊（只看一次桌面時相機不會再看）

    def check_drop(self, o, seen):
        """放下後相機看到的積木（撿取區外的）→ 要不要重放：回傳 (要修正的那塊或 None, 說明)。
        夾爪合上時不會把積木轉正，積木在指間也會滑幾 mm（2026-12-17 實機：角度每次差到 ±16°、位置偶爾差 17 mm），
        放下的位置和角度要靠相機確認。"""
        v = self.cfg.get("gripper", {}).get("verify")
        drop = getattr(self, "last_drop", None)
        if not v or drop is None or self.arm.dry_run or not self.arm.gripper:
            return None, ""
        near = [b for b in seen if b.get("robot_mm") and b.get("raw") == o.get("raw")
                and math.dist(b["robot_mm"][:2], drop[:2]) < v.get("search_mm", 40.0)]
        if not near:                                       # 放到格子裡光線不同，可能認成別的名字：格子中心附近的任何積木
            near = [b for b in seen if b.get("robot_mm") and math.dist(b["robot_mm"][:2], drop[:2]) < v.get("any_mm", 12.0)]
        if not near:
            return None, "放下後在放置格附近沒看到它"
        b = min(near, key=lambda b: math.dist(b["robot_mm"][:2], drop[:2]))
        d = math.dist(b["robot_mm"][:2], drop[:2])
        gy, yw = self.cfg.get("drop_yaw"), b.get("yaw_deg")
        sa = 0.0 if gy is None or yw is None else (yw - gy + 45.0) % 90.0 - 45.0
        da = abs(sa)
        ex, ey = b["robot_mm"][0] - drop[0], b["robot_mm"][1] - drop[1]
        gx, gy2 = self._log_drop(o, drop, b, ex, ey, sa)
        msg = f"落點差 {d:.1f} mm（手臂 x {ex:+.1f}、y {ey:+.1f}；夾爪座標 {gx:+.1f}, {gy2:+.1f}）、角度差 {sa:+.1f}°"
        if d <= v.get("pos_mm", 6.0) and da <= v.get("yaw_deg", 10.0):
            return None, msg
        return b, msg

    def _log_drop(self, o, drop, b, ex, ey, sa):
        """每次放下的誤差記到 out/drop_log.jsonl（找系統性偏差用：一次放準要先知道偏差是不是固定的）。
        夾爪座標：誤差轉回夾爪沒轉時的方向（放下時夾爪轉角 dc），固定在手指上的偏差在這個座標裡會是常數。回傳夾爪座標誤差。"""
        arm = self.arm
        cyaw = getattr(self, "last_corr", (0.0, 0.0, 0.0))[2]
        dc = arm.grasp_c(self.cfg.get("drop_yaw") - cyaw) if self.cfg.get("drop_yaw") is not None else None
        c0 = self.cfg["orientation"]["c"]
        a = math.radians(self.cfg.get("gripper", {}).get("c_sign", 1.0) * ((c0 if dc is None else dc) - c0))
        gx, gy = math.cos(a) * ex + math.sin(a) * ey, -math.sin(a) * ex + math.cos(a) * ey
        cx, cy, cyaw = getattr(self, "last_corr", (0.0, 0.0, 0.0))
        rec = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), cls=o.get("cls"), raw=o.get("raw"), corr=[cx, cy, cyaw],
                   pick=o.get("robot_mm"), pick_yaw=o.get("yaw_deg"), grasp_c=arm.grasp_c(o.get("yaw_deg")),
                   drop=list(drop), drop_c=dc, seen=b.get("robot_mm"), seen_yaw=b.get("yaw_deg"),
                   err_xy=[round(ex, 2), round(ey, 2)], err_grip=[round(gx, 2), round(gy, 2)], err_yaw=round(sa, 2))
        try:
            OUT.mkdir(parents=True, exist_ok=True)
            with open(OUT / "drop_log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=float) + "\n")
        except OSError:
            pass
        return gx, gy

    def missed(self, o, t, seen):
        """放下後看到的撿取區物體裡，同色的那塊還在原處（25 mm 內）＝沒夾到。只有實機夾爪才判斷。
        2026-12-17 實機：只看一次就連續撿時沒有確認，三塊都沒夾到還報「已放進」。"""
        if self.arm.dry_run or not self.arm.gripper or not self.cfg.get("gripper", {}).get("verify"):
            return None
        near = [b for b in seen if b.get("robot_mm") and b.get("raw") == o.get("raw") and math.dist(b["robot_mm"][:2], t[:2]) < 25.0]
        return min(near, key=lambda b: math.dist(b["robot_mm"][:2], t[:2])) if near else None

    def refine(self, b):
        """把放歪的積木（相機量到的位置、角度）重新夾起，放回同一格。"""
        try:
            aimed, dyaw, self.last_corr = self.aim(self.last_drop)
            self.arm.pick_and_place(b["robot_mm"], aimed, yaw=b.get("yaw_deg"), then=self.look, drop_yaw=dyaw)
        except Unsafe as e:
            raise ArmError(str(e)) from e

    def park(self):
        self.arm.park()

    def look(self):
        """拍照姿勢：不擋住還沒撿的積木（watch）和剛放的格子。"""
        if self.cfg.get("_calib_now") is not None:        # 動態校準修正過的標定
            cam = tuple(self.cfg["_calib_now"][1])
        else:
            if getattr(self, "_cam", None) is None:
                from eco_robot.vision import handeye
                self._cam = tuple(handeye.load_calib(self.cfg["calib"])[1])
            cam = self._cam
        self.arm.look(list(getattr(self, "watch", [])) + list(getattr(self, "watch_drop", [])), cam)

    def observe_at(self, pose):
        """放下後確認的拍照姿勢（gripper.verify.pose）：經縮回點到 (x, y) 上方，再直線到 z。"""
        x, y, z = (float(v) for v in pose)
        self.arm.travel(x, y)
        if abs(z - self.cfg["transit_z"]) > 1e-6:
            self.arm.move_to(x, y, z, motion=1)

    def sleep(self, s):
        self.arm.hold(s)

    def on_abort(self):
        self.arm.cancel()

    def pump_off(self):
        self.arm.ee_off()                                  # 吸盤關氣泵；夾爪張開

    def close(self):
        self.arm.close()


# ============================================================ 桌面來源
def fake_object(cls, conf, x, y, h=0.02, z_table=65.0):
    """撿取區上的物體（x、y 公尺，手臂座標），格式同 HandEyeLocator.locate 的輸出（robot_mm：頂面中心 mm）。"""
    z = z_table + h * 1000
    return dict(cls=cls, zh=CLASS_ZH.get(cls, cls), conf=round(conf, 3), center=[x, y, (z + z_table) / 2000],
                robot_mm=[round(x * 1000, 1), round(y * 1000, 1), z], yaw_deg=0.0,
                suction=dict(x=x, y=y, z=z / 1000, flat=True), depth_ok=True, note="")


def zone_xy(i, n):
    """把第 i 個物體排在撿取區（x 15～23 cm、y -7～7 cm）的格子上，互相錯開。"""
    cols = max(1, math.ceil(math.sqrt(n)))
    r, c = divmod(i, cols)
    rows = max(1, math.ceil(n / cols))
    x = 0.15 + 0.08 * (r + 0.5) / rows
    y = -0.07 + 0.14 * (c + 0.5) / cols
    return round(x, 4), round(y, 4)


class SimScene:
    """假的桌面。spec 例：'plastic*2,metal,paper_container,general'。撿起來的物體從桌面消失。"""
    name = "sim"

    def __init__(self, spec, seed=0):
        rnd = random.Random(seed)
        names = []
        for part in filter(None, (p.strip() for p in spec.split(","))):
            cls, _, n = part.partition("*")
            if cls not in CLASS_ZH:
                raise SystemExit(f"未知類別 {cls}，可用：{', '.join(CLASS_ZH)}")
            names += [cls] * int(n or 1)
        self.table = [fake_object(c, rnd.uniform(0.6, 0.95), *zone_xy(i, len(names)))
                      for i, c in enumerate(names)]

    def refresh(self):
        pass

    def observe(self, driver, quick=False, at=None):
        return list(self.table)

    def picked(self, o):
        self.table = [t for t in self.table if t is not o]

    def close(self):
        pass


class PhotoScene(SimScene):
    """用實拍照片跑辨識模型：一張照片＝一個桌面。偵測框中心按比例放到撿取區（假座標）。
    桌面撿空了，下次掃描或下指令時換下一張。"""
    name = "photos"

    def __init__(self, folder, model, device=None, conf=0.35):
        import glob

        from eco_robot.vision.model_zoo import load_detector
        self.files = sorted(glob.glob(os.path.join(folder, "*.jpg")) + glob.glob(os.path.join(folder, "*.png")))
        if not self.files:
            raise SystemExit(f"{folder} 沒有照片")
        print(f"載入辨識模型 {model}…")
        self.det = load_detector(model, conf, device)
        self.idx, self.table, self.photo = -1, [], None

    def refresh(self):
        if self.table:
            return
        import cv2
        self.idx = (self.idx + 1) % len(self.files)
        self.photo = os.path.basename(self.files[self.idx])
        img = cv2.imread(self.files[self.idx])
        H, W = img.shape[:2]
        self.table = []
        for d in self.det.predict(img):
            x1, y1, x2, y2 = (float(t) for t in d.box)
            u, v = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
            # 畫面上方＝離手臂遠（x 大），畫面左邊＝ y 正
            self.table.append(fake_object(d.cls, float(d.conf), round(0.23 - 0.08 * v, 4), round(0.07 - 0.14 * u, 4)))
        print(f"桌面照片：{self.photo}，偵測到 " +
              ("、".join(f"{o['zh']}({o['conf']:.2f})" for o in self.table) or "（沒有）"))


class CameraScene:
    """觀察前手臂先收回（不擋相機），拍照、辨識、定位。locator 決定用哪套相機與標定。"""

    def __init__(self, name, source, locate, settle, avg, dry=False, check=None):
        self.name, self.src, self.locate = name, source, locate
        self.check = check                                   # (bgr) → 錯誤訊息或 ""：相機有沒有被碰動
        self.settle, self.avg, self.n = settle, avg, 0
        # 乾跑時手臂沒有真的拿走東西：記住撿過的位置，之後的畫面當作那裡已經清掉
        self.dry, self.gone = dry, []
        # 每次啟動一個資料夾（out/arm_<時間>/001.jpg …），之後的執行不會蓋掉之前的照片
        self.save_dir = OUT / f"arm_{time.strftime('%Y%m%d_%H%M%S')}"

    def refresh(self):
        pass

    def observe(self, driver, quick=False, at=None):
        """拍照定位。quick：放下後確認用，只拍一張、等 settle_quick 秒（積木是手臂放的，畫面裡沒有手在動）；
        at：在這個姿勢 (x, y, z) 拍（gripper.verify.pose），不必回停靠點；預設回停靠點。"""
        import cv2
        if at is not None and hasattr(driver, "observe_at"):
            driver.observe_at(at)
        else:
            getattr(driver, "look", driver.park)()     # 分揀中的拍照姿勢（沒有就回停靠點）
        driver.sleep(getattr(self, "settle_quick", self.settle) if quick else self.settle)
        from eco_robot.vision.handeye import stable_objects
        for k in range(1 if quick else 3):                  # 連拍兩張比對：有手或東西在動就重拍
            color, depth = self.src.read_avg(self.avg)
            if k == 0 and self.check is not None:
                why = self.check(color, depth, driver)
                if why:
                    raise CameraMoved(why)
            objs, vis = self.locate(color, depth)
            if quick:
                break
            objs, ok = stable_objects(objs, self.locate(*self.src.read_avg(self.avg))[0])
            if ok:
                break
            driver.sleep(self.settle)
        self.n += 1
        self.save_dir.mkdir(parents=True, exist_ok=True)
        cv2.imencode(".jpg", vis)[1].tofile(str(self.save_dir / f"{self.n:03d}.jpg"))   # imwrite 不支援中文路徑
        if self.gone:
            objs = [o for o in objs if not (o.get("suction") and any(
                math.dist((o["suction"]["x"], o["suction"]["y"]), g) < 0.015 for g in self.gone))]
        return objs

    def picked(self, o):
        if self.dry and o.get("suction"):
            self.gone.append((o["suction"]["x"], o["suction"]["y"]))

    def close(self):
        self.src.stop()


class DynamicCheck:
    """每次拍照前：相機、墊子、手臂有沒有被碰動；動了就自動修正手眼標定和墊子上的範圍（vision/dynamic_calib.py）。
    墊子每次都量（任何手臂姿勢都看得到）；墊子相對參考變了，或這次開始還沒量過手臂，就讓手臂回停靠點量手臂。
    動太多（超過 max_mm／max_deg）或對不起來：回傳說明，停下來（要重新標定）。"""

    def __init__(self, cfg, loc, src):
        import copy

        from eco_robot.vision import dynamic_calib as dc
        self.dc, self.cfg, self.loc, self.src = dc, cfg, loc, src
        self.s = dc.settings(cfg)
        self.ref = dc.load_reference(cfg)
        self.cfg_ref = copy.deepcopy(cfg)                  # 參考當下的撿取區、放置格（之後都從這裡搬）
        self.T_mat = self.T_arm = None                    # 目前採用的變換（None＝還沒量過）
        self.kp = {}

    def _big(self, m):
        return m["mm"] > self.s["max_mm"] or m["deg"] > self.s["max_deg"]

    def _same(self, a, b):
        if a is None or b is None:
            return False
        R = a["R"] @ b["R"].T
        mm, deg = self.dc.size(R, a["t"] - R @ b["t"])
        return mm < self.s["recheck_mm"] and deg < self.s["recheck_deg"]

    def _still(self, m):
        return m["mm"] < self.s["still_mm"] and m["deg"] < self.s["still_deg"]

    def __call__(self, color, depth, driver):
        dc = self.dc
        m = dc.measure(self.ref, color, depth, self.src.intr, "mat", self.s, self.kp)
        if "error" in m:
            return f"墊子和參考照片對不起來（{m['error']}）：相機可能被擋住或移動太多，先檢查相機，必要時重新標定"
        if self._big(m):
            return f"墊子或相機移動太多（{m['mm']:.0f} mm、{m['deg']:.1f}°），自動修正不了：重新標定"
        if self.T_arm is not None and self._same(m, self.T_mat):
            return ""
        if driver is not None and hasattr(driver, "park"):             # 量手臂：手臂要在停靠點（和參考同一個姿勢）
            driver.park()
            driver.sleep(0.3)
            color, depth = self.src.read_avg(3)
            m = dc.measure(self.ref, color, depth, self.src.intr, "mat", self.s, self.kp)
            if "error" in m or self._big(m):
                return "回停靠點後墊子對不起來或移動太多：重新標定"
        a = dc.measure(self.ref, color, depth, self.src.intr, "arm", self.s, self.kp)
        if "error" in a:
            return f"手臂和參考照片對不起來（{a['error']}）：手臂被擋住或移動太多，必要時重新標定"
        if self._big(a):
            return f"手臂相對相機移動太多（{a['mm']:.0f} mm、{a['deg']:.1f}°），自動修正不了：重新標定"
        self.apply(m, a)
        return ""

    def apply(self, m, a):
        import numpy as np
        dc = self.dc
        I = dict(R=np.eye(3), t=np.zeros(3), mm=0.0, deg=0.0)
        sm, sa = self._still(m), self._still(a)
        mm_, aa = (I if sm else m), (I if sa else a)
        calib = dc.corrected_calib(self.ref, (aa["R"], aa["t"]))
        f, ang = dc.region_map(self.ref, calib, (mm_["R"], mm_["t"]))
        self.loc.R, self.loc.t = calib
        det = getattr(self.loc, "det", None)
        if det is not None and hasattr(det, "R"):
            det.R, det.t = calib
        dc.apply_regions(self.cfg_ref, self.cfg, f, ang)
        self.cfg["_calib_now"] = calib                    # 驅動算遮擋（相機中心）用
        if sm and sa:
            what = ""
        elif not sm and not sa and self._near(m, a):
            what = "相機"                                  # 墊子和手臂在畫面裡一起動＝相機動了
        elif not sm and sa:
            what = "墊子"
        elif sm and not sa:
            what = "手臂"
        else:
            what = "相機和墊子或手臂"
        c0 = next(iter(self.cfg_ref.get("drop_cells", {}).values()), [[0.0, 0.0]])[0]
        cell = f(c0[0], c0[1], self.cfg_ref["z_table"])
        if what:
            print(f"  動態校準：{what}動了。墊子在相機裡 {m['mm']:.1f} mm／{m['deg']:.2f}°（{m['n']} 點），"
                  f"手臂 {a['mm']:.1f} mm／{a['deg']:.2f}°（{a['n']} 點）；已修正手眼標定和撿取區、放置格"
                  f"（第一格 ({c0[0]:.0f}, {c0[1]:.0f}) → ({cell[0]:.1f}, {cell[1]:.1f})，格線轉 {ang - math.degrees(math.atan2(0, 100)):+.2f}°）")
        else:
            print(f"  動態校準：都沒動（墊子 {m['mm']:.1f} mm、手臂 {a['mm']:.1f} mm）")
        dc.log(dict(what=what or "沒動", mat=[m["mm"], m["deg"], m["n"]], arm=[a["mm"], a["deg"], a["n"]],
                    cell0=[c0[0], c0[1]], cell0_now=list(cell), grid_turn=ang))
        self.T_mat, self.T_arm = m, a

    def _near(self, m, a):
        R = m["R"] @ a["R"].T
        mm, deg = self.dc.size(R, m["t"] - R @ a["t"])
        return mm < 3 * self.s["still_mm"] and deg < 3 * self.s["still_deg"]


def handeye_scene(a, cfg):
    import numpy as np

    from eco_robot.vision import handeye
    if a.block_refs:
        cfg.setdefault("block", {})["refs"] = a.block_refs
    loc = handeye.HandEyeLocator(handeye.make_detector(a.detector, a.model, a.device, cfg),
                                 handeye.load_calib(cfg["calib"]), cfg)
    src = handeye.open_source(a.source, cfg)

    def locate(color, depth):
        objs = loc.locate(color, depth, src.intr)
        for o in objs:
            item = f"（{o['raw']}）" if o.get("source") == "block" and o.get("raw") else ""
            print(f"  [{o['zh']}{item} {o['conf']:.2f}] 手臂座標(mm)={o['robot_mm']} {o['note']}")
        for o in loc.rejected:
            print(f"  （略過 {o['raw'] or o['zh']}：{o['note']}）")
        scene.occupied = [o["robot_mm"][:2] for o in loc.outside]   # 撿取區外的積木：放置格滿了沒
        scene.outside = list(loc.outside)                            # 放下後確認落點、角度用
        return objs, handeye.draw(color, objs, loc.rejected)
    from eco_robot.vision import dynamic_calib
    ref = dynamic_calib.load_reference(cfg)
    dyn = None
    if ref is not None:
        R, t = handeye.load_calib(cfg["calib"])
        if np.allclose(ref["R"], R, atol=1e-6) and np.allclose(ref["t"], t, atol=1e-3):
            dyn = DynamicCheck(cfg, loc, src)
        else:                                             # 參考是舊標定時存的：不能拿來修
            print("  ⚠ 動態校準參考照片是舊標定時存的：先跑 scripts/calibration/handeye/dynamic_ref.py 重存；這次只檢查相機有沒有被碰動")

    def moved(color, depth=None, driver=None):
        if dyn is not None and depth is not None:
            return dyn(color, depth, driver)
        from eco_robot.vision import camera_check
        ok, px, why = camera_check.check(cfg, color)
        if why and ok:
            print("  ", why)
        elif px is not None:
            print(f"  相機畫面和標定時差 {px:.1f} 像素")
        return "" if ok else why
    scene = CameraScene("handeye", src, locate, a.settle, a.avg, dry=a.dry, check=None if a.dry else moved)
    scene.settle_quick = cfg.get("gripper", {}).get("verify", {}).get("settle_s", 0.3)
    return scene


# ============================================================ 指令執行
class Server:
    def __init__(self, a):
        self.a = a
        self.ctl = Control()
        from eco_robot.vision import handeye
        cfg = handeye.load_config()
        if a.scene != "handeye":
            a.dry = True                                   # 假桌面、照片：手臂一律乾跑
        self.driver = WlkataDriver(self.ctl, a, cfg)
        self.scene = (handeye_scene(a, cfg) if a.scene == "handeye" else SimScene(a.objects, a.seed) if a.scene == "sim"
                      else PhotoScene(a.photos, a.model, a.device))
        self.allowed = self.driver.allowed
        self.job = None
        self.driver.start()

    def busy(self):
        return self.job is not None and self.job.is_alive()

    def start(self, fn, *args):
        self.job = threading.Thread(target=fn, args=args, daemon=True)
        self.job.start()

    def wanted(self, o, pick):
        return o["cls"] in pick and o["conf"] >= self.a.min_conf

    def choose(self, objs, failed, pick):
        """依信心排序，挑第一個：要撿的類別、信心夠、手臂撿得到、沒失敗過的物體。"""
        for o in sorted(objs, key=lambda o: -o["conf"]):
            if not self.wanted(o, pick):
                continue
            t = self.driver.target(o)
            if t is None:
                continue
            xy = (o["suction"]["x"] * M2CM, o["suction"]["y"] * M2CM)
            if any(math.dist(xy, f) < 2.0 for f in failed):
                continue
            return o, t, xy
        return None, None, None

    # ---------------------------------------------------------------- 撿
    def sort_once(self, cmd):
        """看一次桌面就記下所有要撿的物體，依序連續撿完（中間不再拍照）；每塊放進還空著的格子，不重複放同一格。
        撿完再看一次：上一輪看不清楚、現在認得出來的再撿一輪（最多 3 輪；2026-12-20 實機：鋁箔包第一次看不清楚，
        沒撿就報「撿完了」）。最後回報還留在桌上的（沒夾到、到不了）和看不清楚的。"""
        pick = [c for c in cmd["classes"] if c in self.allowed]
        want = None if cmd.get("quantity") == "all" else int(cmd.get("quantity", 1))
        picked, left, reason, note, unsure = {}, 0, "clear", "", []
        try:
            self.scene.refresh()
            objs = self.scene.observe(self.driver)
            self.driver.placed = []
            tried = []                                     # 這次已經撿過（或試過）的位置：下一輪不再撿
            for rnd in range(3):                           # 撿完再看一次：上一輪看不清楚的，現在認得出來就再撿（最多 3 輪）
                self.driver.occupied = getattr(self.scene, "occupied", [])
                todo = [(o, self.driver.target(o)) for o in objs if self.wanted(o, pick)
                        and not (o.get("robot_mm") and any(math.dist(o["robot_mm"][:2], q) < 20.0 for q in tried))]
                todo = [(o, t) for o, t in todo if t is not None]
                left = sum(self.wanted(o, pick) for o in objs)
                pos = self.driver.cfg["park"][:2] if hasattr(self.driver, "cfg") else (0.0, 0.0)
                plan = []
                while todo:                                    # 由近到遠：每次撿離上一個最近的
                    k = min(range(len(todo)), key=lambda i: math.dist(todo[i][1][:2], pos))
                    plan.append(todo.pop(k)); pos = plan[-1][1][:2]
                if not plan:
                    break
                print(f"  {'看一次桌面' if rnd == 0 else '再看一次'}：要撿 {len(plan)} 個", [o["zh"] for o, _ in plan])
                for i, (o, t) in enumerate(plan):
                    if want is not None and sum(picked.values()) >= want:
                        break
                    self.ctl.checkpoint()
                    self.driver.watch = [t2[:2] for _, t2 in plan[i + 1:]]   # 還沒撿的：拍照時手臂不能擋住
                    tried.append(tuple(t[:2]))
                    emit(event="picking", cls=o["cls"], zh=o["zh"], item=o.get("raw", "") if o.get("source") == "block" else "",
                         conf=round(o["conf"], 2), xyz=[round(float(v), 1) for v in t], unit="mm")
                    ok, t0 = False, time.time()
                    for attempt in range(2):                   # 沒夾到（積木還在原處）：用相機重新量到的位置再夾一次
                        t1 = time.time()
                        try:
                            self.driver.pick_place(o, t)
                        except ArmError as e:
                            print("  ⚠", e)
                            self.driver.pump_off()
                            break
                        t2 = time.time()
                        m = self.verify_drop(o, t) if self.driver.cfg.get("gripper", {}).get("verify") else None
                        print(f"  計時：{o['zh']} 夾放 {t2 - t1:.1f} 秒、確認 {time.time() - t2:.1f} 秒")
                        if m is None:
                            ok = True
                            break
                        print(f"  ⚠ 沒夾到{o['zh']}：積木還在 {m['robot_mm'][:2]}" + ("，重新定位再夾一次" if attempt == 0 else "，跳過"))
                        emit(event="missed", cls=o["cls"], zh=o["zh"])
                        self.driver.placed.pop()                # 那格其實沒放東西
                        o, t = m, self.driver.target(m)
                        if t is None:
                            break
                    if not ok:
                        continue
                    self.scene.picked(o)
                    picked[o["cls"]] = picked.get(o["cls"], 0) + 1
                    print(f"  計時：{o['zh']} 共 {time.time() - t0:.1f} 秒")
                    emit(event="placed", cls=o["cls"], zh=o["zh"], count=sum(picked.values()))
                objs = self.scene.observe(self.driver)      # 這一輪撿完再看一次：剩下的、上一輪看不清楚的
                if want is not None and sum(picked.values()) >= want:
                    break
            left = sum(self.wanted(o, pick) for o in objs)  # 最後一次看到的：沒夾到、到不了的還在桌上
            unsure = [o for o in objs if 0 < o["conf"] < self.a.min_conf and o.get("robot_mm")]
            if unsure:
                note = f"還有 {len(unsure)} 塊看不清楚是什麼，沒有撿"
                print("  ⚠", note, [(o.get("raw") or o["zh"], round(o["conf"], 2), o["robot_mm"][:2]) for o in unsure])
            reason = "done" if want is not None and sum(picked.values()) >= want else ("stuck" if left else "clear")
        except Aborted:
            reason = "stopped"
            self._safe(self.driver.on_abort)
        except CameraMoved as e:
            print("  ⚠", e)
            reason, note = "camera_moved", str(e)
            self._safe(self.driver.pump_off)
        except Exception as e:
            print("  ⚠", repr(e))
            reason = "error"
            self._safe(self.driver.pump_off)
        finally:
            self.ctl.abort.clear()
            self.ctl.go.set()
            if reason != "error":
                self._safe(self.driver.park)
        emit(event="done", reason=reason, classes=pick, wanted=cmd.get("quantity"),
             picked=dict(picked), left=max(left, 0), note=note, unsure=len(unsure) if reason in ("clear", "stuck", "done") else 0)

    def sort(self, cmd):
        if getattr(self.driver, "plan_once", False):
            return self.sort_once(cmd)
        pick = [c for c in cmd["classes"] if c in self.allowed]
        want = None if cmd.get("quantity") == "all" else int(cmd.get("quantity", 1))
        picked, failed, last, left, reason, note = {}, [], None, 0, "clear", ""
        try:
            self.scene.refresh()
            while want is None or sum(picked.values()) < want:
                self.ctl.checkpoint()
                objs = self.scene.observe(self.driver)
                if last is not None and any(
                        o.get("suction") and math.dist((o["suction"]["x"] * M2CM, o["suction"]["y"] * M2CM), last) < 2.0
                        for o in objs):
                    print("  上一個物體還在原位，判定吸取失敗")
                    failed.append(last)
                left = sum(self.wanted(o, pick) for o in objs)
                o, t, xy = self.choose(objs, failed, pick)
                if o is None:
                    reason = "stuck" if left else "clear"
                    break
                emit(event="picking", cls=o["cls"], zh=o["zh"], item=o.get("raw", "") if o.get("source") == "block" else "",
                     conf=round(o["conf"], 2),
                     xyz=[round(float(v), 1) for v in t], unit="mm")
                self.driver.occupied = getattr(self.scene, "occupied", [])
                try:
                    self.driver.pick_place(o, t)
                except ArmError as e:                      # 到不了：記下來換下一個
                    print("  ⚠", e)
                    self.driver.pump_off()
                    failed.append(xy)
                    last = None
                    continue
                self.scene.picked(o)
                self.verify_drop(o)
                last = xy
                picked[o["cls"]] = picked.get(o["cls"], 0) + 1
                left -= 1
                emit(event="placed", cls=o["cls"], zh=o["zh"], count=sum(picked.values()))
            else:
                reason = "done"
        except Aborted:
            reason = "stopped"
            self._safe(self.driver.on_abort)
        except CameraMoved as e:
            print("  ⚠", e)
            reason, note = "camera_moved", str(e)
            self._safe(self.driver.pump_off)
        except Exception as e:  # 手臂警報、相機、模型等其他錯誤：關吸盤、回報
            print("  ⚠", repr(e))
            reason = "error"
            self._safe(self.driver.pump_off)
        finally:
            self.ctl.abort.clear()
            self.ctl.go.set()
            if reason != "error":
                self._safe(self.driver.park)
        emit(event="done", reason=reason, classes=pick, wanted=cmd.get("quantity"),
             picked=dict(picked), left=max(left, 0), note=note)

    def verify_drop(self, o, t=None):
        """放下後拍照確認：積木還在原處＝沒夾到，回傳那塊（相機重新量到的位置）；
        有放進格子就確認位置和角度，歪了就重夾、放回同一格（gripper.verify.tries 次），回傳 None。只有相機場景、實機夾爪才做。"""
        if not hasattr(self.driver, "check_drop") or not hasattr(self.scene, "outside"):
            return None
        v = self.driver.cfg.get("gripper", {}).get("verify", {})
        tries, pose = v.get("tries", 2), v.get("pose")

        def look(at):
            try:
                return self.scene.observe(self.driver, quick=True, at=at)
            except TypeError:                              # 舊介面（測試用的假場景）
                return self.scene.observe(self.driver)
        for k in range(tries + 1):
            objs = look(pose)
            if pose is not None and "沒看到" in self.driver.check_drop(o, self.scene.outside)[1]:
                print("  確認姿勢看不到放下的積木（可能被手臂擋住），回停靠點重拍")
                objs = look(None)
            if k == 0 and t is not None and hasattr(self.driver, "missed"):
                m = self.driver.missed(o, t, objs)
                if m is not None:
                    return m
            b, msg = self.driver.check_drop(o, self.scene.outside)
            if msg:
                print(f"  放置確認：{msg}")
            if b is None:
                return None
            if k == tries:
                print("  已修正 %d 次，照原樣留在格子裡" % tries if tries else "  （不重夾，照原樣留在格子裡；誤差記到 out/drop_log.jsonl）")
                return None
            emit(event="adjusting", cls=o["cls"], zh=o["zh"], note=msg)
            try:
                self.driver.refine(b)
            except ArmError as e:
                print("  ⚠ 修正失敗：", e)
                self.driver.pump_off()
                return None
        return None

    @staticmethod
    def _safe(fn):
        try:
            fn()
        except Exception as e:
            print("  ⚠", fn.__name__, repr(e))

    # ---------------------------------------------------------------- 其他指令
    def summary(self, objs):
        """掃描結果。pickable＝真的會去撿（類別要撿、信心夠、手臂撿得到）；sure=False 是信心不夠、不會去撿的。"""
        def num(v):
            return None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), 3)
        return [dict(cls=o["cls"], zh=o["zh"], item=o.get("raw", "") if o.get("source") == "block" else "", conf=round(float(o["conf"]), 2), center=[num(v) for v in o["center"]],
                     sure=bool(o["conf"] >= self.a.min_conf), note=o.get("note", ""),
                     pickable=bool(self.wanted(o, self.allowed) and self.driver.target(o) is not None)) for o in objs]

    def scan(self, cmd):
        try:
            self.scene.refresh()
            objs = self.scene.observe(self.driver)
            emit(id=cmd.get("id"), reply="scan", objects=self.summary(objs), photo=getattr(self.scene, "photo", None))
        except Aborted:
            emit(id=cmd.get("id"), reply="scan", error="stopped", objects=[])
        except CameraMoved as e:
            print("  ⚠", e)
            emit(id=cmd.get("id"), reply="scan", error="camera_moved", note=str(e), objects=[])
        except Exception as e:
            print("  ⚠", repr(e))
            emit(id=cmd.get("id"), reply="scan", error=str(e), objects=[])
        finally:
            self.ctl.abort.clear()
            self.ctl.go.set()

    def go_home(self, cmd):
        try:
            self.driver.park()
        except Aborted:
            pass
        finally:
            self.ctl.abort.clear()
            self.ctl.go.set()
        emit(event="home")

    def handle(self, cmd):
        it = cmd.get("intent")
        if it == "stop":
            self.ctl.abort.set()
            self.ctl.go.set()
            busy = self.busy()
            if not busy:
                self.ctl.abort.clear()
                self._safe(self.driver.pump_off)
            emit(event="stopped", was_busy=busy)
        elif it == "pause":
            self.ctl.go.clear()
            emit(event="paused", was_busy=self.busy())
        elif it == "resume":
            self.ctl.go.set()
            emit(event="resumed", was_busy=self.busy())
        elif self.busy():
            emit(event="busy", intent=it, id=cmd.get("id"))
        elif it == "pick_and_place":
            self.start(self.sort, cmd)
        elif it == "scan":
            self.start(self.scan, cmd)
        elif it == "go_home":
            self.start(self.go_home, cmd)
        else:
            emit(event="error", message=f"看不懂的指令 {it}")

    def close(self):
        self.ctl.abort.set()
        self.ctl.go.set()
        if self.job is not None:
            self.job.join(timeout=10)
        self.ctl.abort.clear()
        try:
            self._safe(self.driver.pump_off)
            self._safe(self.driver.park)
        finally:
            self.scene.close()
            self.driver.close()


def main(a):
    srv = Server(a)
    emit(event="ready", scene=srv.scene.name, driver=srv.driver.name, dry=a.dry, pick=srv.allowed)
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                cmd = json.loads(line)
            except json.JSONDecodeError:
                emit(event="error", message="不是 JSON：" + line[:60])
                continue
            srv.handle(cmd)
    except KeyboardInterrupt:
        pass
    finally:
        srv.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", choices=["sim", "photos", "handeye"], default="sim")
    ap.add_argument("--detector", choices=["block", "yolo", "color"], default="color", help="handeye 用：顏色積木（預設）、圖片積木或垃圾分類模型")
    ap.add_argument("--block-refs", help="圖片積木的參考圖資料夾（預設 config/handeye.json 的 block.refs）")
    ap.add_argument("--objects", default="plastic*2,metal,paper_container,glass,general,food_waste",
                    help="sim 桌面上的物體，例：plastic*2,metal,general")
    ap.add_argument("--photos", default=os.path.join(ROOT, "assets", "demo_photos"))
    ap.add_argument("--source", default=None, help="handeye：離線影像資料夾（預設接相機）")
    ap.add_argument("--model", default="own+edwin")
    ap.add_argument("--device", default=None)
    ap.add_argument("--port", default=None, help="手臂序列埠（預設看設定檔）")
    ap.add_argument("--dry", action="store_true", help="不連接手臂，只印出指令")
    ap.add_argument("--dry-sleep", type=float, default=0.3, help="乾跑時每步等幾秒")
    ap.add_argument("--min-conf", type=float, default=0.5)
    ap.add_argument("--avg", type=int, default=5, help="深度取幾張中位數")
    ap.add_argument("--settle", type=float, default=1.0, help="手臂收回後等幾秒再拍照")
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
