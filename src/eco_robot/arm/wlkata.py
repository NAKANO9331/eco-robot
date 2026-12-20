"""
WLKATA Mirobot 直角座標驅動（沿用 E:/Hand-eye/auto_pick_color.py 的寫法，座標 mm）
==================================================================================
和 Hand-eye 一樣用 wlkatapython：write_coordinate(motion, 0, x, y, z, a=0, b=5, c=0)、pump(1/2/0)；
裝舵機夾爪時（config effector = gripper）改用 pwm_write(S)：張開 open_s、夾緊 close_s。
取放順序也相同：移到搬運高度 → 垂直下降 → 開吸盤等 1 秒 → 抬升 → 移到放置點上方 → 下降 →
吹氣 0.2 秒、關吸盤 → 抬升 → 回待機點（不擋鏡頭）。

不同的地方：
  * 每個動作後等手臂回到 Idle，等待中每 0.1 秒檢查一次「停止／暫停」（checkpoint）。
    要停止時送 cancel()（wlkatapython 的 o117，取消目前的動作與緩衝區）並關吸盤。
  * Hand-eye 用 wait_idle=False，wait_until_idle() 會直接返回、靠控制板的指令緩衝依序執行；
    這裡自己查狀態等 Idle，才能在動作中途停下。
  * dry_run：不連線，只印出要送的指令。
所有序列埠操作都在同一個執行緒（撿取工作的執行緒），不和停止指令搶序列埠。
"""
import math
import time


class WlkataError(RuntimeError):
    pass


class Unsafe(WlkataError):
    """安全檢查不讓動（還沒送出任何指令）：撿取時換下一個物體就好，不是手臂故障。"""


class WlkataArm:
    def __init__(self, cfg, port=None, dry_run=False, checkpoint=None, dry_sleep=0.05, verbose=True):
        self.cfg, self.dry_run, self.verbose = cfg, dry_run, verbose
        self.checkpoint = checkpoint or (lambda: None)
        self.dry_sleep = dry_sleep
        self.log = []                                  # 乾跑時送出的指令（測試用）
        self.arm = None
        self.pos = None                                # 最後送到的位置；不確定時為 None
        if not dry_run:
            import wlkatapython as w
            self.arm = w.Mirobot(transport=w.Uart(), wait_idle=False, idle_timeout_ms=30000)
            self.arm.connect(port or cfg["port"])
            print("Mirobot 連線：", port or cfg["port"], self.arm.get_state())

    def _say(self, msg):
        self.log.append(msg)
        if self.verbose:
            print("wlkata>", msg)

    # ---------------------------------------------------------------- 基本動作
    def wait_idle(self, timeout=30.0):
        """等手臂回到 Idle；等待中可被停止／暫停打斷。"""
        if self.dry_run:
            end = time.time() + self.dry_sleep
            while time.time() < end:
                self.checkpoint()
                time.sleep(0.01)
            return
        time.sleep(0.15)                               # 指令剛送出時狀態可能還是 Idle
        end = time.time() + timeout
        while time.time() < end:
            self.checkpoint()
            try:
                st = self.arm.get_state()
            except Exception as e:                     # 序列埠偶爾回傳黏在一起的狀態行（2026-12-16 實機，標定第 14 點中斷）
                if "parse failed" not in str(e):
                    raise
                time.sleep(0.1)
                continue
            if st == "Idle":
                return
            if st in ("Alarm", "Offline"):
                raise WlkataError(f"手臂狀態 {st}，需要重新 homing")
            time.sleep(0.1)
        raise WlkataError("等手臂完成動作逾時")

    def home(self):
        self.pos = None
        self._say("homing")
        if not self.dry_run:
            self.arm.homing()
            self.arm.speed(self.cfg["speed"])
        self._spd = self.cfg["speed"]
        self.wait_idle(60)

    def _speed(self, v):
        """切換移動速度（同一個速度不重送）。"""
        if v and v != getattr(self, "_spd", None):
            self._say(f"speed {v}")
            if not self.dry_run:
                self.arm.speed(int(v))
            self._spd = v

    def move_to(self, x, y, z, motion=0, c=None):
        """motion 0 = 快速、1 = 直線。座標四捨五入到 0.1 mm（避免 E110 Line overflow）。
        c：工具繞垂直軸轉的角度（度），預設用設定檔 orientation 的 c；自我標定時用來把吸著的積木轉 180°。"""
        o = dict(self.cfg["orientation"])
        if c is not None:
            o["c"] = round(float(c), 1)
        x, y, z = round(float(x), 1), round(float(y), 1), round(float(z), 1)
        min_x = self.cfg.get("min_x")
        if min_x is not None and x < min_x:                # 相機裝在手臂後方：往後縮手肘會撞到相機（2026-12-15 實機）
            raise Unsafe(f"安全檢查：x = {x} 小於 {min_x}，太靠近底座，不執行")
        reach = self.cfg.get("reach_max")
        if reach is not None and math.hypot(x, y) > reach:   # 控制器會回軟體限位／超出工作範圍（2026-12-16 實測 r = 300 到不了）
            raise Unsafe(f"安全檢查：({x}, {y}) 離底座 {math.hypot(x, y):.0f} mm，超過 {reach}，到不了")
        z_floor = self.cfg.get("z_floor")
        if z_floor is not None and z < z_floor - 1e-6:       # 夾爪指尖離桌面至少幾 mm：絕不往桌面下壓
            raise Unsafe(f"安全檢查：z = {z} 低於 {z_floor}（指尖會碰到桌面），不執行")
        if self.pos == (x, y, z, o["c"]):              # 已經在那裡（例如連續兩次回待機點）
            return
        self._say(f"move motion={motion} x={x} y={y} z={z}" + (f" c={o['c']}" if c is not None else ""))
        if not self.dry_run:
            self.arm.write_coordinate(motion, 0, x=x, y=y, z=z, a=o["a"], b=o["b"], c=o["c"])
        self.pos = None                                # 動作完成前被打斷就不知道停在哪
        self.wait_idle()
        self._check_arrived(x, y, z)
        self.pos = (x, y, z, o["c"])

    def _check_arrived(self, x, y, z, tol=3.0):
        """控制器有時不執行到不了的點、也不回錯誤（2026-12-20 實機：離底座 118 mm 降到 z 68，0.7 秒就回 Idle、
        手臂停在上方，夾爪在空中合上）。動作完成後讀一次座標，沒到就丟 Unsafe（當成到不了，換下一個）。"""
        if self.dry_run:
            return
        try:
            self.arm.get_status()
            s = self.arm.state_all
            at = (float(s["coordinate_X"]), float(s["coordinate_Y"]), float(s["coordinate_Z"]))
        except Exception as e:                         # 狀態讀不到就不檢查（不因為檢查本身中斷動作）
            print("  （讀不到手臂座標，略過到位檢查）", repr(e))
            return
        d = math.dist(at, (x, y, z))
        if d > tol:
            raise Unsafe(f"手臂沒有到 ({x}, {y}, {z})：停在 ({at[0]:.1f}, {at[1]:.1f}, {at[2]:.1f})，"
                         f"差 {d:.0f} mm，控制器沒執行（多半是到不了）")

    # ---------------------------------------------------------------- 末端工具（吸盤或舵機夾爪）
    @property
    def gripper(self):
        return self.cfg.get("effector", "pump") == "gripper"

    def pump(self, n):
        if self.gripper:                               # 夾爪和氣泵同一條 M3 S 訊號：pump(1) 會送 S1000 給舵機
            raise WlkataError("裝的是夾爪，不能送氣泵指令")
        self._say(f"pump {n}")
        if not self.dry_run:
            self.arm.pump(n)

    def _ee(self, s):
        self._say(f"gripper S{s}")
        if not self.dry_run:
            self.arm.pwm_write(int(s))

    def open(self):
        """下降之前：夾爪張開（吸盤不用做事）。"""
        if self.gripper:
            self._ee(self.cfg["gripper"]["open_s"])
            self.hold(self.cfg["gripper"].get("move_s", 0.4))

    def _ee_seq(self, seq, last):
        """夾爪依序轉到 seq 的每個位置（每步停 step_s）；沒設 seq 就直接到 last。"""
        g = self.cfg["gripper"]
        if not seq:
            self._ee(last)
            self.hold(g.get("move_s", 0.4))
            return
        for v in seq:
            self._ee(v)
            self.hold(g.get("step_s", 0.25))

    def grip(self):
        """在抓取高度：夾緊／吸住。夾爪：grip_seq 分段慢慢合上、稍微鬆開再夾緊，讓積木（還貼著桌面）在兩指間擺正
        （一次直接合上時積木不會被轉正，2026-12-17 實機角度每次差到 ±16°）。"""
        if self.gripper:
            self._ee_seq(self.cfg["gripper"].get("grip_seq"), self.cfg["gripper"]["close_s"])
        else:
            self.pump(1)
            self.hold(self.cfg["pump_hold_s"])

    def release(self):
        """在放下高度：張開／吹氣放開。夾爪：release_seq 分段張開，不要一下彈開把積木撥歪。"""
        if self.gripper:
            self._ee_seq(self.cfg["gripper"].get("release_seq"), self.cfg["gripper"]["open_s"])
        else:
            self.pump(2)
            self.hold(0.2)
            self.pump(0)

    def ee_off(self):
        """停止／結束：氣泵關掉；夾爪張開（同樣是放開手上的東西）。"""
        if self.gripper:
            self._ee(self.cfg["gripper"]["open_s"])
        else:
            self.pump(0)

    def grasp_z(self, z_top):
        """物體頂面高度 → 抓取時的手臂 z。吸盤：頂面再壓一點；夾爪：指尖停在離桌面 grip_h（積木下半段），不碰桌面。"""
        if self.gripper:
            return z_top - self.cfg.get("block_height_mm", 20.0) + self.cfg["gripper"]["grip_h"]
        return z_top + self.cfg["z_press_offset"]

    def grasp_c(self, yaw):
        """積木在手臂座標轉了 yaw 度 → 夾爪轉角 c（正方形積木每 90° 一樣，取最近的 ±45° 內）；吸盤不轉。"""
        c0 = self.cfg["orientation"]["c"]
        if not self.gripper or yaw is None:
            return None
        d = (float(yaw) - self.cfg["gripper"].get("yaw0", 0.0) + 45.0) % 90.0 - 45.0
        return c0 + self.cfg["gripper"].get("c_sign", 1.0) * d

    def tool_xy(self, x, y, c=None):
        """要讓夾爪指尖中心落在 (x, y)，手臂該下的 (x, y) 指令。指尖中心不在 J6 轉軸上（gripper.tcp_offset），
        偏移跟著 c 轉；不補的話夾爪一轉，夾的位置就偏 10～17 mm（2026-12-15 實機）。吸盤原樣回傳。"""
        off = self.cfg.get("gripper", {}).get("tcp_offset") if self.gripper else None
        if not off:
            return x, y
        c0 = self.cfg["orientation"]["c"]
        a = math.radians(self.cfg["gripper"].get("c_sign", 1.0) * ((c0 if c is None else c) - c0))
        ox, oy = off
        return x - (math.cos(a) * ox - math.sin(a) * oy), y - (math.sin(a) * ox + math.cos(a) * oy)

    def hold(self, s):
        """固定等待（吸盤建立吸力），也可被停止打斷。"""
        end = time.time() + (min(s, self.dry_sleep) if self.dry_run else s)
        while time.time() < end:
            self.checkpoint()
            time.sleep(0.02)

    def cancel(self):
        """停止目前動作並清掉緩衝的指令，再關吸盤／張開夾爪。在被打斷的那個執行緒呼叫。"""
        self._say("cancel")
        self.pos = None
        if not self.dry_run:
            try:
                self.arm.cancel()
            finally:
                if self.gripper:
                    self.arm.pwm_write(int(self.cfg["gripper"]["open_s"]))
                else:
                    self.arm.pump(0)

    def travel(self, x, y, c=None):
        """移到 (x, y) 上方 transit_z。手臂伸長時直接轉（關節移動）會掃到相機的三腳架（2026-12-16 實機差點撞到）：
        先直線縮回縮回點 retract（底座前方），再直線伸到目標上方；直線不會伸得比起點、終點更遠。
        夾爪的轉角 c 在伸出去那段一起轉好。沒設 retract 就照舊直接關節移動。"""
        tz, hub = self.cfg["transit_z"], self.cfg.get("retract")
        self._speed(self.cfg.get("speed_transit", self.cfg["speed"]))   # 搬運高度的中間移動用快速度
        try:
            self._travel(x, y, c, tz, hub)
        finally:
            self._speed(self.cfg["speed"])                  # 之後的下降、夾取、放下用原本的速度

    def _travel(self, x, y, c, tz, hub):
        if not hub:
            self.move_to(x, y, tz, motion=0, c=c)
            return
        hx, hy = hub[:2]
        if self.pos is None:                               # 位置不明（剛歸位、被打斷）：直線回縮回點
            self.move_to(hx, hy, tz, motion=1, c=c)
        else:
            px, py, pz, pc = self.pos
            keep = None if pc == self.cfg["orientation"]["c"] else pc
            if pz < tz - 1e-6:                             # 還在低處：先直線往上
                self.move_to(px, py, tz, motion=1, c=keep)
            # 短距離（重夾放歪的積木、同一格附近）直接平移，不必繞回縮回點：手臂沒有大幅轉動，不會掃到相機
            near = math.dist((px, py), (x, y)) <= self.cfg.get("local_move_mm", 30.0)
            if not near and math.dist((px, py), (hx, hy)) > 1.0 and math.dist((x, y), (hx, hy)) > 1.0:
                self.move_to(hx, hy, tz, motion=1, c=keep)
        self.move_to(x, y, tz, motion=1, c=c)

    def park(self):
        """回待機點（不擋鏡頭）。先經縮回點到待機點上方（見 travel），比 transit_z 低時再直線往下：
        不會掃過桌上的積木；待機點放低，手肘馬達盒在俯拍畫面上才不會蓋住積木（2026-12-15 實機）。"""
        tz = self.cfg["transit_z"]
        x, y, z = self.cfg["park"][:3]
        if not self.cfg.get("retract"):                     # 沒設縮回點：照舊（同 Hand-eye）
            self.move_to(x, y, max(tz, z), motion=0)
            if z < tz:
                self.move_to(x, y, z, motion=1)
            return
        self.travel(x, y)
        if abs(z - tz) > 1e-6:                             # 待機點比 transit_z 低或高：直線上下
            self.move_to(x, y, z, motion=1)

    def close(self):
        if self.arm is not None:
            self.arm.close()
            self.arm = None

    # ---------------------------------------------------------------- 取放
    def pick_z(self, z_top):
        return self.grasp_z(z_top)

    def look(self, watch=(), cam=None, z_plane=None):
        """分揀中拍照：停到不會在畫面上擋住 watch（還沒撿的積木、剛放的格子）的地方就好，不必每次回停靠點
        （2026-12-20 使用者要求）。依序試：原地抬高到 look_stay_z（放完積木就在格子上方，幾乎不用移動）、
        look 姿勢、停靠點 park；用 occlusion.blocks 沿相機視線檢查會不會擋到。到不了就試下一個。
        cam：相機中心（手臂座標，手眼標定的 t）；沒給就照舊回 park。"""
        from eco_robot.arm import occlusion
        if cam is None:
            return self.park()
        zp = self.cfg["z_table"] + 20.0 if z_plane is None else z_plane
        cands = []
        park = tuple(float(v) for v in self.cfg["park"][:3])
        if self.pos is not None and math.dist(self.pos[:3], park) < 1.0:
            return                                         # 已經在停靠點（刻意放低，手肘不入鏡）：不動
        if self.pos is not None:
            px, py, _, pc = self.pos
            cands += [("stay", (px, py, float(z)), pc) for z in self.cfg.get("look_stay_z", [180.0, 220.0])]
        if self.cfg.get("look"):
            cands.append(("look", tuple(float(v) for v in self.cfg["look"][:3]), None))
        for kind, p, c in cands:
            hit = occlusion.blocks(p, watch, cam, zp, self.cfg.get("arm_radius_mm", 30.0))
            if hit:
                continue
            try:
                if kind == "stay":
                    keep = None if c == self.cfg["orientation"]["c"] else c
                    self.move_to(*p, motion=1, c=keep)     # 原地直線往上：不轉、不掃
                else:
                    self.travel(p[0], p[1])
                    if abs(p[2] - self.cfg["transit_z"]) > 1e-6:
                        self.move_to(*p, motion=1)
                return
            except Unsafe as e:
                print(f"  ⚠ 拍照姿勢 {p} 到不了，換下一個：", e)
                self.pos = None
        self.park()

    def pick_and_place(self, xyz, drop, yaw=None, then=None, drop_yaw=None):
        """xyz：物體頂面中心（mm）；drop：放置點（mm）；yaw：積木在手臂座標轉了幾度（夾爪對齊用）。同 Hand-eye pick_and_place。
        then：放完後去哪（預設回停靠點 park；分揀時用 look）。drop_yaw：放下時對齊的角度（預設設定檔 drop_yaw；放置補償會改）。"""
        c, tz = self.cfg, self.cfg["transit_z"]
        x, y = xyz[0] + c["x_offset"], xyz[1] + c["y_offset"]
        z = self.grasp_z(xyz[2])
        rot = self.grasp_c(yaw)
        x, y = self.tool_xy(x, y, rot)
        dx, dy, dz = drop
        # 放下時積木的邊對齊格線：夾著的積木和指尖平行，夾爪轉到「對齊 drop_yaw 角度的積木」的 c 即可
        gy = c.get("drop_yaw") if drop_yaw is None else drop_yaw
        dc = self.grasp_c(gy) if self.gripper and gy is not None else None
        dx, dy = self.tool_xy(dx, dy, dc)
        if self.gripper:                                   # 放置點的 z 是吸盤用的；夾爪放在積木剛好貼桌的高度
            dz = c["z_table"] + c["gripper"]["grip_h"] + c["gripper"].get("drop_lift", 2.0)
        self.travel(x, y, rot)
        self.open()
        self.move_to(x, y, z, motion=1, c=rot)
        self.grip()
        self.move_to(x, y, tz, motion=1, c=rot)
        self.travel(dx, dy, dc)
        self.move_to(dx, dy, dz, motion=1, c=dc)
        self.release()
        self.move_to(dx, dy, tz, motion=1, c=dc)
        (then or self.park)()
