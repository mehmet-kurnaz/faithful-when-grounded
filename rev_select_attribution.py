"""
rev_select_attribution.py  --  does the evidence attribution depend on reusing the test? (section 3)
===================================================================================================
Stage 4 picks, per dataset and classifier, the attribution with the highest
interpolation AOPC gain on the explained instances, and stage 6 then tests the
regions with interpolation deletion. This script checks whether that choice
would change if selection did not reuse the evaluation:

  sel_interp      the choice actually used (interpolation fill, all instances)
  sel_mean/noise  choice under a fill that is NOT used in the region test
  sel_half        choice made on half of the instances (even positions),
                  with the selected method's gain then measured on the other half

Only RDST has two candidates (shapelet, occlusion); MiniROCKET has occlusion
only, so its choice is fixed by design. Needs only the stage-3 CSVs.
Output: results/xai_rev/select/selection.csv
"""

import os
import glob
import pandas as pd

import xai_config as C
from rev_common import REV


def pick(df):
    s = df.groupby("method")["aopc_gain"].mean()
    return s.idxmax(), s


if __name__ == "__main__":
    rows = []
    for p in sorted(glob.glob(os.path.join(C.DIRS["stage3"], "*__fold0.csv"))):
        df = pd.read_csv(p)
        df = df[df.method != "random"]
        ds, model = df.dataset.iloc[0], df.model.iloc[0]
        r = {"dataset": ds, "model": model, "candidates": "/".join(sorted(df.method.unique()))}
        for fill in ("interp", "mean", "noise"):
            m, s = pick(df[df.fill == fill])
            r[f"sel_{fill}"] = m
            for meth, v in s.items():
                r[f"gain_{fill}_{meth}"] = round(float(v), 4)
        ip = df[df.fill == "interp"]
        even = ip[ip.instance % 2 == 0]
        odd = ip[ip.instance % 2 == 1]
        m_half, _ = pick(even)
        r["sel_half"] = m_half
        r["heldout_gain_selected"] = round(float(odd[odd.method == m_half].aopc_gain.mean()), 4)
        r["heldout_gain_best"] = round(float(odd.groupby("method").aopc_gain.mean().max()), 4)
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(REV["select"], "selection.csv"), index=False)
    for c in ("sel_mean", "sel_noise", "sel_half"):
        agree = (out[c] == out["sel_interp"]).mean()
        print(f"{c:10s} agrees with the interpolation choice on {agree:.0%} of units")
    print(out.groupby(["model", "sel_interp"]).size())
