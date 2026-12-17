"""Replay real-person recordings through the full voice flow (speech recognition → routing → answer), timing to the first spoken sentence.
Usage:   python scripts/eval/replay_human.py A01
On 'Did you mean XX?' (county confirmation) it answers 「對」 automatically; it cancels confirmation prompts for arm commands and never actually sends a command."""
from eco_robot.paths import ROOT as R
import json, sys, time
from pathlib import Path
import soundfile as sf
from eco_robot.voice import asr
from eco_robot.rag.engine import Rag
from eco_robot.voice.chat import Assistant, load_voice_rag
who = sys.argv[1]; Q = [json.loads(l) for l in open(R / f"eval/questions/human_{who}.jsonl", encoding="utf-8")]
log = R / "voice/_replay.log"; log.unlink(missing_ok=True)
T, spoken, t0 = [], [], [0]
def say(t):
    if not spoken: T.append(time.time() - t0[0])
    spoken.append(t); return True
b = Assistant(load_voice_rag(), say, log=log)
asr.transcribe(sf.read(R / Q[0]["file"], dtype="float32")[0])  # warm-up
first = []
for x in Q:
    spoken.clear(); t0[0] = time.time()
    h = asr.transcribe(sf.read(R / x["file"], dtype="float32")[0]); ta = time.time() - t0[0]
    k, _ = b.handle(h)
    line = f"{x['kind']:<11} {k:<14} 原句：{x['text']} | 聽成：{h} | 辨識 {ta:.2f}s 首句 {T[-1]:.2f}s\n   → {' '.join(spoken)[:200]}"
    if k == "confirm_county":
        spoken.clear(); t0[0] = time.time(); k2, _ = b.handle("對"); line += f"\n   對 → {k2}（首句 {T[-1]:.2f}s）：{' '.join(spoken)[:200]}"
    if x["kind"] == "question": first.append(T[-1] if k != "confirm_county" else T[-2])
    if k == "command": b.handle("不要")
    b.pending = b.ask_q = b.guess = None
    print(line, flush=True)
s = sorted(first); print("問答首句（含辨識）中位 %.2f 最大 %.2f (n=%d)" % (s[len(s) // 2], s[-1], len(s)))
print("送出的指令數：", len(log.read_text(encoding="utf-8").splitlines()) if log.exists() else 0); log.unlink(missing_ok=True)
