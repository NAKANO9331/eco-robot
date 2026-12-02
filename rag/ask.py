"""試用：ask.py [--county 臺北市] [--level 國小|國高中|大專] [--speak] [問題]；不給問題則進入對話。"""
import argparse, subprocess, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from engine import Rag
ap = argparse.ArgumentParser()
ap.add_argument("--county"); ap.add_argument("--level", choices=["國小", "國高中", "大專"], default="國高中")
ap.add_argument("--speak", action="store_true"); ap.add_argument("q", nargs="*")
a = ap.parse_args()
rag = Rag()


def one(q):
    r = rag.ask(q, a.county, a.level)
    print("\n" + r.text)
    for n in r.notes if r.kind == "answer" else []:
        print("※ " + n)
    for d in r.sources:
        print("  來源：%s／%s %s%s" % (d["agency"], d["title"], d["source_url"], "（待核對：%s）" % d["review_reason"] if d["needs_review"] else ""))
    if a.speak:
        subprocess.run(["say", "-v", "Meijia", Rag.speak(r)])


if a.q:
    one(" ".join(a.q))
else:
    print("輸入問題，空白行結束。")
    while True:
        q = input("> ").strip()
        if not q:
            break
        one(q)
