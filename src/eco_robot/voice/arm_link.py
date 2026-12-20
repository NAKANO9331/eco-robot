r"""手臂轉接層：用子程序啟動手臂伺服程式（python -m eco_robot.arm.server），把確認過的指令送過去，收回進度。

    link = ArmLink("sim")            # 模式見 MODES
    link.send({"intent": "pick_and_place", ...})   # 不等，進度從 link.notices() 拿
    link.scan()                      # 等辨識結果（掃描桌面）

手臂程式和語音用同一個 Python 環境；分開成子程序是為了讓相機、模型、手臂的錯誤不會拖垮對話。
"""
import json
import os
import queue
import subprocess
import sys
import threading
import time

from eco_robot.paths import ROOT

# sim：假桌面；photos：實拍照片跑辨識（假座標）；dry／real：Hand-eye 實機（D405＋手眼標定＋WLKATA 直角座標），dry 手臂只印指令；
# 除了 real 以外，手臂都不連線。
MODES = {"sim": ["--scene", "sim", "--dry"], "photos": ["--scene", "photos", "--dry"],
         "dry": ["--scene", "handeye", "--dry"], "real": ["--scene", "handeye"]}
NUM_ZH = {1: "一", 2: "兩", 3: "三", 4: "四", 5: "五", 6: "六", 7: "七", 8: "八", 9: "九", 10: "十"}
ZH = {"paper": "紙類", "paper_container": "紙容器", "plastic": "塑膠類", "metal": "金屬類",
      "glass": "玻璃類", "general": "一般垃圾", "food_waste": "廚餘"}


def n_zh(n):
    return NUM_ZH.get(n, str(n))


def count_text(counts):
    """{"plastic": 2, "metal": 1} → 「兩個塑膠類、一個金屬類」"""
    return "、".join("%s個%s" % (n_zh(n), ZH.get(c, c)) for c, n in counts.items() if n)


TOO_DARK = "畫面太暗，看不清桌面，我先不撿。請把燈打開再試。"
CAMERA_MOVED = "相機好像被碰動了，現在的位置和標定時不一樣，我先不撿。請把相機放回原位，或重新標定。"


def describe_done(ev):
    """撿完的事件 → 要唸的一句話。"""
    p, left, r = ev.get("picked") or {}, ev.get("left", 0), ev.get("reason")
    got = count_text(p)
    if r == "stopped":
        return "停下前已經放好了%s。" % got if got else ""  # 「已停止」由對話端先說了
    if r == "camera_moved":
        return TOO_DARK if "太暗" in (ev.get("note") or "") else CAMERA_MOVED
    if r == "error":
        return "手臂或相機出了問題，已經停下來。" + ("先放好了%s。" % got if got else "")
    if not got:
        if ev.get("unsure"):
            return "桌上有%s個我看不清楚是什麼，沒有撿，請把它轉個方向再試一次。" % n_zh(ev["unsure"])
        return {"stuck": "桌上有要撿的東西，但手臂吸不到或到不了。"}.get(r, "桌上沒有找到要撿的東西。")
    s = "撿好了，%s已經放進回收桶。" % got
    if r == "stuck" and left:
        s += "還有%s個吸不到或到不了。" % n_zh(left)
    if ev.get("unsure"):
        s += "還有%s個我看不清楚是什麼，沒有撿，請把它轉個方向再試一次。" % n_zh(ev["unsure"])
    return s


def describe_scan(objs):
    if not objs:
        return "桌上沒有看到東西。"
    sure = [o for o in objs if o.get("sure", True)]
    unsure = len(objs) - len(sure)
    if not sure:
        return "桌上好像有%s樣東西，但我看不清楚是什麼，不會去撿。" % n_zh(unsure)
    counts, items = {}, {}
    for o in sure:
        counts[o["cls"]] = counts.get(o["cls"], 0) + 1
        if o.get("item"):  # 圖片積木：參考圖的物品名（寶特瓶、鋁罐…）
            items.setdefault(o["cls"], []).append(o["item"])
    n = sum(o["pickable"] for o in sure)
    s = "桌上有%s。" % "、".join("%s個%s" % (n_zh(k), ZH.get(c, c)) + ("（%s）" % "、".join(dict.fromkeys(items[c])) if c in items else "")
                              for c, k in counts.items())
    s += "其中可回收、我能撿的有%s個。" % n_zh(n) if n else "這些我都不能撿。"
    return s + ("另外有%s樣我看不清楚，不會去撿。" % n_zh(unsure) if unsure else "")


class ArmLink:
    def __init__(self, mode="sim", extra=(), ready_timeout=180):
        env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
        self.p = subprocess.Popen([sys.executable, "-u", "-m", "eco_robot.arm.server", *MODES[mode], *extra], cwd=str(ROOT),
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", env=env)
        self.mode, self.q, self.replies, self.ready = mode, queue.Queue(), {}, threading.Event()
        self.cv, self.next_id, self.busy = threading.Condition(), 0, False
        threading.Thread(target=self._read, daemon=True).start()
        t0 = time.time()
        while not self.ready.wait(0.2):
            if self.p.poll() is not None or time.time() - t0 > ready_timeout:
                raise RuntimeError("手臂程式沒有啟動成功（模式 %s）" % mode)

    @property
    def alive(self):
        return self.p.poll() is None

    def _read(self):
        for line in self.p.stdout:
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "reply" in ev:
                with self.cv:
                    self.replies[ev.get("id")] = ev; self.cv.notify_all()
                continue
            e = ev.get("event")
            if e == "ready":
                self.ready.set(); continue
            if e == "picking":
                self.busy = True
                print("   （手臂：吸取 %s%s，信心 %.2f，位置 %s %s）" % (ev["zh"], "（%s）" % ev["item"] if ev.get("item") else "", ev["conf"], ev["xyz"], ev.get("unit", "")), flush=True)
            elif e == "missed":
                print("   （手臂：%s沒夾到）" % ev["zh"], flush=True)
            elif e == "adjusting":
                print("   （手臂：%s放歪了（%s），重夾放正）" % (ev["zh"], ev.get("note", "")), flush=True)
            elif e == "placed":
                print("   （手臂：%s已放進回收桶）" % ev["zh"], flush=True)
            elif e == "done":
                self.busy = False
                t = describe_done(ev)
                if t:
                    self.q.put(t)
            elif e == "busy":
                if ev.get("id") is not None:  # 掃描被拒：讓 scan() 不用等到逾時
                    with self.cv:
                        self.replies[ev["id"]] = dict(ev, error="busy"); self.cv.notify_all()
                self.q.put("手臂還在忙，請等它做完，或說「停止」。")
            elif e == "home":
                self.q.put("手臂回到原位了。")
            elif e == "error":
                print("   （手臂：%s）" % ev.get("message"), flush=True)
        self.busy = False
        self.q.put("手臂程式結束了，之後的指令只會記下來。")

    def send(self, c):
        if not self.alive:
            return False
        if c.get("intent") == "pick_and_place":
            self.busy = True
        self.p.stdin.write(json.dumps(c, ensure_ascii=False) + "\n"); self.p.stdin.flush()
        return True

    def scan(self, timeout=60):
        """掃描桌面：回傳物體清單（含 cls、zh、conf、pickable），失敗回傳 None。"""
        with self.cv:
            self.next_id += 1; i = self.next_id
        if not self.send({"intent": "scan", "id": i}):
            return None
        with self.cv:
            self.cv.wait_for(lambda: i in self.replies or not self.alive, timeout)
            r = self.replies.pop(i, None)
        self.last_scan_error = None if r is None else r.get("error")
        return None if r is None or r.get("error") else r["objects"]

    def notices(self):
        out = []
        while not self.q.empty():
            out.append(self.q.get_nowait())
        return out

    def has_notice(self):
        return not self.q.empty()

    def wait_idle(self, timeout=60):
        """等手臂做完目前的工作（測試用）。"""
        t0 = time.time()
        while self.busy and self.alive and time.time() - t0 < timeout:
            time.sleep(0.05)
        time.sleep(0.1)

    def close(self):
        if self.alive:
            try:
                self.p.stdin.close()
                self.p.wait(15)
            except Exception:
                self.p.kill()
