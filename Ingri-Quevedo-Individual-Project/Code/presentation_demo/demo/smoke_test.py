"""Headless check of the two live demos: the ship counter (slide 4) and the time machine (slide 7).

    cd Final-Group-Presentation
    python demo/smoke_test.py            # add --live to also run the detector once (30-60 s on a CPU)

Prints every exception and error box. Exit code 0 = the slide works on this machine.
"""
import argparse
import os
import sys
import time
from pathlib import Path

from streamlit.testing.v1 import AppTest

HERE = Path(__file__).resolve().parents[1]
os.chdir(HERE)
sys.path.insert(0, str(HERE))

ap = argparse.ArgumentParser()
ap.add_argument("--live", action="store_true", help="also press 'Run the detector live'")
args = ap.parse_args()

problems = []


def check(at, step):
    for e in at.exception:
        problems.append(f"{step}: EXCEPTION {e.value}")
    for e in at.error:
        problems.append(f"{step}: ERROR BOX {e.value}")
    print(f"{step:40s} {'ok' if not (at.exception or at.error) else 'PROBLEM'}")


at = AppTest.from_file("app.py", default_timeout=300)
at.run()
at.switch_page("slides/04_ships.py")
at.run()
check(at, "open slide 4 (ship counter)")
for place in at.radio(key="sc_place").options[:-1]:
    at.radio(key="sc_place").set_value(place).run()
    check(at, f"ship counter: {place[:28]}")
    stored = [c.value for c in at.caption if c.value.startswith("Stored run")]
    print(f"{'':40s} stored result: {'yes' if stored else 'NO (run demo/precompute.py)'}")
at.radio(key="sc_place").set_value(at.radio(key="sc_place").options[0]).run()   # labelled chips have no second date
at.toggle(key="sc_compare").set_value(True).run()
check(at, "compare both dates")
at.slider(key="sc_thr").set_value(0.5).run()
check(at, "threshold 0.5")
if args.live:
    t = time.time()
    btn = [b for b in at.button if b.label == "Run the detector live"][0]
    btn.click().run()
    check(at, f"live detector run ({time.time() - t:.0f} s)")
at.toggle(key="sc_math").set_value(True).run()
check(at, f"training-and-math toggle ({len(at.latex)} equations)")
at.switch_page("slides/07_results.py")
at.run()
check(at, "open slide 7 (time machine)")
for preset in at.selectbox(key="tm_preset").options:
    at.selectbox(key="tm_preset").set_value(preset).run()
    check(at, f"time machine: {preset[:26]}")
at.toggle(key="tm_reveal").set_value(True).run()
check(at, "reveal")
for page in sorted(str(f.relative_to(HERE)).replace("\\", "/") for f in (HERE / "slides").glob("*.py")):
    at.switch_page(page)
    at.run()
    check(at, page)

print("\n" + ("\n".join(problems) if problems else "SMOKE TEST PASSED"))
sys.exit(1 if problems else 0)
