"""
WLKATA Mirobot 直角座標驅動（沿用 E:/Hand-eye/auto_pick_color.py 的寫法，座標 mm）
==================================================================================
和 Hand-eye 一樣用 wlkatapython：write_coordinate(motion, 0, x, y, z, a=0, b=5, c=0)、pump(1/2/0)。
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
import time


class WlkataError(RuntimeError):
    pass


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
            st = self.arm.get_state()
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
        self.wait_idle(60)

    def move_to(self, x, y, z, motion=0):
        """motion 0 = 快速、1 = 直線。座標四捨五入到 0.1 mm（避免 E110 Line overflow）。"""
        o = self.cfg["orientation"]
        x, y, z = round(float(x), 1), round(float(y), 1), round(float(z), 1)
        if self.pos == (x, y, z):                      # 已經在那裡（例如連續兩次回待機點）
            return
        self._say(f"move motion={motion} x={x} y={y} z={z}")
        if not self.dry_run:
            self.arm.write_coordinate(motion, 0, x=x, y=y, z=z, a=o["a"], b=o["b"], c=o["c"])
        self.pos = None                                # 動作完成前被打斷就不知道停在哪
        self.wait_idle()
        self.pos = (x, y, z)

    def pump(self, n):
        self._say(f"pump {n}")
        if not self.dry_run:
            self.arm.pump(n)

    def hold(self, s):
        """固定等待（吸盤建立吸力），也可被停止打斷。"""
        end = time.time() + (min(s, self.dry_sleep) if self.dry_run else s)
        while time.time() < end:
            self.checkpoint()
            time.sleep(0.02)

    def cancel(self):
        """停止目前動作並清掉緩衝的指令，再關吸盤。在被打斷的那個執行緒呼叫。"""
        self._say("cancel")
        self.pos = None
        if not self.dry_run:
            try:
                self.arm.cancel()
            finally:
                self.arm.pump(0)

    def park(self):
        """回待機點（右上角，不擋鏡頭）。"""
        tz = self.cfg["transit_z"]
        self.move_to(*self.cfg["park"][:2], max(tz, self.cfg["park"][2]), motion=0)

    def close(self):
        if self.arm is not None:
            self.arm.close()
            self.arm = None

    # ---------------------------------------------------------------- 取放
    def pick_z(self, z_top):
        return z_top + self.cfg["z_press_offset"]

    def pick_and_place(self, xyz, drop):
        """xyz：物體頂面中心（mm）；drop：放置點（mm）。同 Hand-eye pick_and_place。"""
        c, tz = self.cfg, self.cfg["transit_z"]
        x, y = xyz[0] + c["x_offset"], xyz[1] + c["y_offset"]
        z = self.pick_z(xyz[2])
        dx, dy, dz = drop
        self.move_to(x, y, tz, motion=0)
        self.move_to(x, y, z, motion=1)
        self.pump(1)
        self.hold(c["pump_hold_s"])
        self.move_to(x, y, tz, motion=1)
        self.move_to(dx, dy, tz, motion=0)
        self.move_to(dx, dy, dz, motion=1)
        self.pump(2)
        self.hold(0.2)
        self.pump(0)
        self.move_to(dx, dy, tz, motion=1)
        self.park()
