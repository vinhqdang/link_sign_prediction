"""Does the gain of delay-randomised training on validation data announce the gain on test data?

usage: paper_valgain.py RESULTS_CSV...   (lsp.lag results with LagBoost and FreshBoost)
Exploratory: computed after the test results were known.
"""
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
FINITE = ["delay1", "delay7", "delay30", "delay90"]
THR = 0.005

d = pd.concat([pd.read_csv(f) for f in sys.argv[1:]])
d = d[(d["subset"] == "all") & d["model"].isin(["LagBoost", "FreshBoost"])
      & d["state"].isin(["delay0"] + FINITE + ["delayfrozen"])]
m = d.groupby(["dataset", "state", "model"])[["val_auc", "auc"]].mean().unstack("model")
g = pd.DataFrame({"val_gain": m["val_auc"]["LagBoost"] - m["val_auc"]["FreshBoost"],
                  "test_gain": m["auc"]["LagBoost"] - m["auc"]["FreshBoost"]})
g.to_csv(ROOT / "results/lag/validation_gain.csv")
x = g[g.index.get_level_values("state").isin(FINITE)]
agree = int(((x["val_gain"] > THR) == (x["test_gain"] > THR)).sum())
mac = {"valCells": len(x), "valAgree": agree, "valRho": f"{spearmanr(x.val_gain, x.test_gain)[0]:.2f}"}
(ROOT / "paper/numbers_val.tex").write_text(
    "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
print(mac)
