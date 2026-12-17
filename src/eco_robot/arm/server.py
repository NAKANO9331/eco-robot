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
    {"event": "done", "reason": "done|clear|stuck|stopped|error", "picked": {...}, "left": n}
    {"event": "busy"} {"event": "paused"} {"event": "resumed"} {"event": "stopped"} {"event": "home"}

stdout 只放上面的 JSON；手臂指令與其他訊息都印到 stderr（終端看得到）。

桌面來源（--scene）：
  handeye  ★實機：D405＋Hand-eye 手眼標定（vision/handeye.py），--detector block（貼圖片的積木，vision/blocks.py）、yolo（垃圾分類）或 color（顏色積木）
           手臂用 WLKATA Mirobot 直角座標（arm/wlkata.py），設定在 config/handeye.json
  camera   RealSense＋ArUco 標定（vision/locate_objects.py），手臂用舊專案移植的角度模式（arm/mirobot.py）
  photos   拿 assets/demo_photos 的實拍照片跑辨識模型，物體放到撿取區的假座標（不需相機）
  sim      假的桌面（--objects 指定），不需模型（測語音流程最快）
--source 資料夾：handeye／camera 改用離線影像。--dry：手臂不連線，只印指令。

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

from eco_robot.paths import ROOT

PROTO = sys.stdout          # 協定專用；其他 print 一律改到 stderr
sys.stdout = sys.stderr
for s in (PROTO, sys.stderr):
    try:
        s.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

from eco_robot.arm.mirobot import ArmError, MirobotArm, reachable  # noqa: E402
from eco_robot.arm.wlkata import Unsafe  # noqa: E402

M2CM = 100.0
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


def load_bins():
    with open(os.path.join(ROOT, "config", "bins.json"), encoding="utf-8") as fh:
        cfg = json.load(fh)
    return cfg.get("bins", {}), cfg.get("pick", ["paper", "paper_container", "plastic", "metal", "glass"])


# ============================================================ 停止與暫停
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
class VoiceArm(MirobotArm):
    """等待改成可以被「停止／暫停」打斷。乾跑時每步只等 dry_sleep 秒（讓測試時來得及喊停）。"""

    def __init__(self, ctl, port=None, dry_run=False, dry_sleep=0.3):
        self.ctl, self.dry_sleep = ctl, dry_sleep
        super().__init__(port, dry_run=dry_run)

    def sleep(self, s=None):
        s = self.cfg["sleep_s"] if s is None else s
        if self.dry_run:
            s = min(s, self.dry_sleep)
        end = time.time() + s
        while True:
            self.ctl.checkpoint()
            left = end - time.time()
            if left <= 0:
                return
            time.sleep(min(0.05, left))


class AngleDriver:
    """arm/mirobot.py（舊 C# 移植：角度模式 G-code、自己的逆運動學，cm）。分類桶在 config/bins.json（公尺）。"""
    name = "angle"

    def __init__(self, ctl, a):
        self.arm = VoiceArm(ctl, a.port, dry_run=a.dry, dry_sleep=a.dry_sleep)
        self.bins, pick = load_bins()
        self.allowed = [c for c in pick if c in self.bins]
        self.press = a.press_cm

    def start(self):
        self.arm.init_action_shake()
        self.arm.arm_back_to_box()

    def target(self, o):
        sp = o.get("suction")
        if sp is None or self.bins.get(o["cls"]) is None:
            return None
        x, y, z = sp["x"] * M2CM, sp["y"] * M2CM, sp["z"] * M2CM - self.press
        return (x, y, z) if reachable(x, y, z) else None

    def pick_place(self, o, t):
        bx, by, bz = (v * M2CM for v in self.bins[o["cls"]])
        self.arm.pick_up_on_xy(*t)
        self.arm.put_down_on_xy(bx, by, bz)

    def park(self):
        self.arm.arm_back_to_box()

    def sleep(self, s):
        self.arm.sleep(s)

    def on_abort(self):
        self.arm.arm_pumping(False)

    def pump_off(self):
        self.arm.arm_pumping(False)

    def close(self):
        self.arm.close()


class WlkataDriver:
    """arm/wlkata.py（Hand-eye 實機：WLKATA Mirobot 直角座標，mm）。放置點在 config/handeye.json 的 drop_zones。"""
    name = "wlkata"

    def __init__(self, ctl, a, cfg):
        from eco_robot.arm.wlkata import WlkataArm
        self.cfg, self.placed = cfg, []
        self.arm = WlkataArm(cfg, a.port, dry_run=a.dry, checkpoint=ctl.checkpoint, dry_sleep=a.dry_sleep)
        _, pick = load_bins()
        self.allowed = [c for c in pick if c in cfg["drop_zones"]]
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

    def pick_place(self, o, t):
        drop = self.drop_for(o["cls"], getattr(self, "occupied", ()))
        try:
            self.arm.pick_and_place(t, drop, yaw=o.get("yaw_deg"))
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
        if not near:
            return None, "放下後在放置格附近沒看到它"
        b = min(near, key=lambda b: math.dist(b["robot_mm"][:2], drop[:2]))
        d = math.dist(b["robot_mm"][:2], drop[:2])
        gy, yw = self.cfg.get("drop_yaw"), b.get("yaw_deg")
        da = 0.0 if gy is None or yw is None else abs((yw - gy + 45.0) % 90.0 - 45.0)
        msg = f"落點差 {d:.1f} mm、角度差 {da:.1f}°"
        if d <= v.get("pos_mm", 6.0) and da <= v.get("yaw_deg", 10.0):
            return None, msg
        return b, msg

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
            self.arm.pick_and_place(b["robot_mm"], self.last_drop, yaw=b.get("yaw_deg"))
        except Unsafe as e:
            raise ArmError(str(e)) from e

    def park(self):
        self.arm.park()

    def sleep(self, s):
        self.arm.hold(s)

    def on_abort(self):
        self.arm.cancel()

    def pump_off(self):
        self.arm.ee_off()                                  # 吸盤關氣泵；夾爪張開

    def close(self):
        self.arm.close()


# ============================================================ 桌面來源
def fake_object(cls, conf, x, y, bins, h=0.03):
    """撿取區上的物體（公尺），格式同 TrashLocator.locate 的輸出。"""
    return dict(cls=cls, zh=CLASS_ZH.get(cls, cls), conf=round(conf, 3), center=[x, y, h / 2],
                size=[0.06, 0.06, h], suction=dict(x=x, y=y, z=h, flat=True), bin=bins.get(cls),
                depth_ok=True)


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

    def __init__(self, spec, bins, seed=0):
        rnd = random.Random(seed)
        names = []
        for part in filter(None, (p.strip() for p in spec.split(","))):
            cls, _, n = part.partition("*")
            if cls not in CLASS_ZH:
                raise SystemExit(f"未知類別 {cls}，可用：{', '.join(CLASS_ZH)}")
            names += [cls] * int(n or 1)
        self.table = [fake_object(c, rnd.uniform(0.6, 0.95), *zone_xy(i, len(names)), bins)
                      for i, c in enumerate(names)]

    def refresh(self):
        pass

    def observe(self, driver):
        return list(self.table)

    def picked(self, o):
        self.table = [t for t in self.table if t is not o]

    def close(self):
        pass


class PhotoScene(SimScene):
    """用實拍照片跑辨識模型：一張照片＝一個桌面。偵測框中心按比例放到撿取區（假座標）。
    桌面撿空了，下次掃描或下指令時換下一張。"""
    name = "photos"

    def __init__(self, folder, model, bins, device=None, conf=0.35):
        import glob

        from eco_robot.vision.model_zoo import load_detector
        self.files = sorted(glob.glob(os.path.join(folder, "*.jpg")) + glob.glob(os.path.join(folder, "*.png")))
        if not self.files:
            raise SystemExit(f"{folder} 沒有照片")
        print(f"載入辨識模型 {model}…")
        self.det = load_detector(model, conf, device)
        self.bins, self.idx, self.table, self.photo = bins, -1, [], None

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
            self.table.append(fake_object(d.cls, float(d.conf), round(0.23 - 0.08 * v, 4), round(0.07 - 0.14 * u, 4), self.bins))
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
        os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)

    def refresh(self):
        pass

    def observe(self, driver):
        import cv2
        driver.park()
        driver.sleep(self.settle)
        from eco_robot.vision.handeye import stable_objects
        for k in range(3):                                  # 連拍兩張比對：有手或東西在動就重拍
            color, depth = self.src.read_avg(self.avg)
            if k == 0 and self.check is not None:
                why = self.check(color)
                if why:
                    raise CameraMoved(why)
            objs, vis = self.locate(color, depth)
            objs, ok = stable_objects(objs, self.locate(*self.src.read_avg(self.avg))[0])
            if ok:
                break
            driver.sleep(self.settle)
        self.n += 1
        cv2.imencode(".jpg", vis)[1].tofile(os.path.join(ROOT, "out", f"voice_{self.n:03d}.jpg"))   # imwrite 不支援中文路徑
        if self.gone:
            objs = [o for o in objs if not (o.get("suction") and any(
                math.dist((o["suction"]["x"], o["suction"]["y"]), g) < 0.015 for g in self.gone))]
        return objs

    def picked(self, o):
        if self.dry and o.get("suction"):
            self.gone.append((o["suction"]["x"], o["suction"]["y"]))

    def close(self):
        self.src.stop()


def handeye_scene(a, cfg):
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
    def moved(color):
        from eco_robot.vision import camera_check
        ok, px, why = camera_check.check(cfg, color)
        if why and ok:
            print("  ", why)
        elif px is not None:
            print(f"  相機畫面和標定時差 {px:.1f} 像素")
        return "" if ok else why
    scene = CameraScene("handeye", src, locate, a.settle, a.avg, dry=a.dry, check=None if a.dry else moved)
    return scene


def aruco_scene(a):
    from eco_robot.vision.camera_rs import open_camera
    from eco_robot.vision.locate_objects import TrashLocator, draw
    loc = TrashLocator(a.model, conf=0.4, device=a.device)
    src = open_camera(a.source)
    return CameraScene("camera", src, lambda c, d: (lambda objs: (objs, draw(c, objs, loc.cam)))(loc.locate(c, d)),
                       a.settle, a.avg, dry=a.dry)


# ============================================================ 指令執行
class Server:
    def __init__(self, a):
        self.a = a
        self.ctl = Control()
        bins, _ = load_bins()
        if a.scene == "handeye":
            from eco_robot.vision import handeye
            cfg = handeye.load_config()
            self.driver = WlkataDriver(self.ctl, a, cfg)
            self.scene = handeye_scene(a, cfg)
        else:
            self.driver = AngleDriver(self.ctl, a)
            self.scene = (SimScene(a.objects, bins, a.seed) if a.scene == "sim" else
                          PhotoScene(a.photos, a.model, bins, a.device) if a.scene == "photos" else aruco_scene(a))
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
        最後再看一次，回報還留在桌上的（沒夾到或到不了）。"""
        pick = [c for c in cmd["classes"] if c in self.allowed]
        want = None if cmd.get("quantity") == "all" else int(cmd.get("quantity", 1))
        picked, left, reason, note = {}, 0, "clear", ""
        try:
            self.scene.refresh()
            objs = self.scene.observe(self.driver)
            self.driver.placed = []
            self.driver.occupied = getattr(self.scene, "occupied", [])
            todo = [(o, self.driver.target(o)) for o in objs if self.wanted(o, pick)]
            todo = [(o, t) for o, t in todo if t is not None]
            left = sum(self.wanted(o, pick) for o in objs)
            pos = self.driver.cfg["park"][:2] if hasattr(self.driver, "cfg") else (0.0, 0.0)
            plan = []
            while todo:                                    # 由近到遠：每次撿離上一個最近的
                k = min(range(len(todo)), key=lambda i: math.dist(todo[i][1][:2], pos))
                plan.append(todo.pop(k)); pos = plan[-1][1][:2]
            print(f"  看一次桌面：要撿 {len(plan)} 個", [o["zh"] for o, _ in plan])
            for o, t in plan:
                if want is not None and sum(picked.values()) >= want:
                    break
                self.ctl.checkpoint()
                emit(event="picking", cls=o["cls"], zh=o["zh"], item=o.get("raw", "") if o.get("source") == "block" else "",
                     conf=round(o["conf"], 2), xyz=[round(float(v), 1) for v in t], unit="mm")
                ok = False
                for attempt in range(2):                   # 沒夾到（積木還在原處）：用相機重新量到的位置再夾一次
                    try:
                        self.driver.pick_place(o, t)
                    except ArmError as e:
                        print("  ⚠", e)
                        self.driver.pump_off()
                        break
                    m = self.verify_drop(o, t) if self.driver.cfg.get("gripper", {}).get("verify") else None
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
                emit(event="placed", cls=o["cls"], zh=o["zh"], count=sum(picked.values()))
            objs = self.scene.observe(self.driver)          # 最後看一次：沒夾到、到不了的還在桌上
            left = sum(self.wanted(o, pick) for o in objs)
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
             picked=dict(picked), left=max(left, 0), note=note)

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
                     xyz=[round(float(v), 1) for v in t], unit="cm" if self.driver.name == "angle" else "mm")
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
        tries = self.driver.cfg.get("gripper", {}).get("verify", {}).get("tries", 2)
        for k in range(tries + 1):
            objs = self.scene.observe(self.driver)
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
                print("  已修正 %d 次，照原樣留在格子裡" % tries)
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
    ap.add_argument("--scene", choices=["sim", "photos", "handeye", "camera"], default="sim")
    ap.add_argument("--detector", choices=["block", "yolo", "color"], default="color", help="handeye 用：顏色積木（預設）、圖片積木或垃圾分類模型")
    ap.add_argument("--block-refs", help="圖片積木的參考圖資料夾（預設 config/handeye.json 的 block.refs）")
    ap.add_argument("--objects", default="plastic*2,metal,paper_container,glass,general,food_waste",
                    help="sim 桌面上的物體，例：plastic*2,metal,general")
    ap.add_argument("--photos", default=os.path.join(ROOT, "assets", "demo_photos"))
    ap.add_argument("--source", default=None, help="handeye／camera：離線影像資料夾（預設接相機）")
    ap.add_argument("--model", default="own+edwin")
    ap.add_argument("--device", default=None)
    ap.add_argument("--port", default=None, help="手臂序列埠（預設看設定檔）")
    ap.add_argument("--dry", action="store_true", help="不連接手臂，只印出指令")
    ap.add_argument("--dry-sleep", type=float, default=0.3, help="乾跑時每步等幾秒")
    ap.add_argument("--min-conf", type=float, default=0.5)
    ap.add_argument("--press-cm", type=float, default=0.3, help="camera（角度模式）：吸盤多壓幾 cm")
    ap.add_argument("--avg", type=int, default=5, help="深度取幾張中位數")
    ap.add_argument("--settle", type=float, default=1.0, help="手臂收回後等幾秒再拍照")
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
