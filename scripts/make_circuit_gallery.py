"""Pre-render feature-map circuits + resource counts for the Streamlit circuit lab.
(Qiskit circuit objects are built here, in the main thread, not inside Streamlit's script thread.)"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import _common  # noqa: F401
from qshield.feature_maps import make_map
from qshield.paths import FIGS, RESULTS

out = FIGS / "gallery"
out.mkdir(exist_ok=True)
rows = []
for name in ("angle", "zz", "iqp"):
    for k in range(2, 9):
        for reps in (1, 2, 3):
            fm = make_map(name, k, reps)
            fig = fm.to_circuit().draw("mpl", fold=30)
            fig.savefig(out / f"{name}_k{k}_r{reps}.png", bbox_inches="tight", dpi=90)
            plt.close(fig)
            rows.append(fm.resources())
pd.DataFrame(rows).to_csv(RESULTS / "gallery_resources.csv", index=False)
print(len(rows), "circuits rendered")
