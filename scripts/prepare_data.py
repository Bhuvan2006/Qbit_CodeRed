"""S0.3/S1.1/S1.2: download dataset (if needed), clean, engineer, split, save."""
import json

import _common  # noqa: F401
from qshield.data import download, prepare
from qshield.paths import RESULTS

if __name__ == "__main__":
    download()
    info = {}
    for mode in ("time", "stratified"):
        out = prepare(mode)
        info[mode] = out["info"]
    (RESULTS / "data_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
