"""One command to reproduce everything:  python scripts/run_all.py  [--split time]"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
split = sys.argv[sys.argv.index("--split") + 1] if "--split" in sys.argv else "time"
steps = [
    ["prepare_data.py"],
    ["run_baselines.py"],
    ["run_qsvm.py", split],
    ["run_nystrom.py", split],
    ["run_router.py", split],
    ["make_demo_data.py"],
    ["run_diagnostics.py", split],
    ["make_circuit_gallery.py"],
    ["run_ablations.py", split],
    ["make_report.py", split],
]
for s in steps:
    print(f"\n=== {' '.join(s)} ===", flush=True)
    subprocess.run([sys.executable, str(HERE / s[0]), *s[1:]], check=True)
