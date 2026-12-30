"""
download_ucr.py  --  download the semantic-subset UCR datasets
==============================================================
Downloads every dataset in ucr_semantics.DATASETS with its ORIGINAL train/test
split (the official UCR/UEA files, via aeon, from timeseriesclassification.com)
and writes them in UCR-2018 layout:

    ucr_data/<Name>/<Name>_TRAIN.tsv     label \t v1 \t v2 ...
    ucr_data/<Name>/<Name>_TEST.tsv
    ucr_data/SUMMARY.csv                 sizes, lengths, classes

Values are written exactly as downloaded (NOT z-normalised); normalisation
happens inside the pipeline. data_io.load_dataset() reads this folder
automatically when your utils.prep_data is not importable.

    python download_ucr.py                 # all datasets in ucr_semantics
    python download_ucr.py GunPoint ECG200 # selected ones
"""

import os
import sys
import numpy as np
import pandas as pd

from ucr_semantics import DATASETS

OUT_ROOT = "ucr_data"


def to_2d(X):
    X = np.asarray(X)
    if X.ndim == 3:
        X = X[:, 0, :]
    return X


def download(name):
    from aeon.datasets import load_classification
    d = os.path.join(OUT_ROOT, name)
    tr_p, te_p = os.path.join(d, f"{name}_TRAIN.tsv"), os.path.join(d, f"{name}_TEST.tsv")
    if os.path.exists(tr_p) and os.path.exists(te_p):
        print(f"  {name}: already downloaded")
    else:
        os.makedirs(d, exist_ok=True)
        for split, path in (("train", tr_p), ("test", te_p)):
            X, y = load_classification(name, split=split)   # official split (Zenodo / tsc.com)
            X = to_2d(X)
            df = pd.DataFrame(X)
            df.insert(0, "label", y)
            df.to_csv(path, sep="\t", header=False, index=False)
    tr = pd.read_csv(tr_p, sep="\t", header=None)
    te = pd.read_csv(te_p, sep="\t", header=None)
    info = {"dataset": name, "role": DATASETS[name]["role"],
            "n_train": len(tr), "n_test": len(te), "length": tr.shape[1] - 1,
            "n_classes": tr[0].nunique(),
            "classes": " ".join(map(str, sorted(tr[0].astype(str).unique())))}
    print(f"  {name}: train={info['n_train']} test={info['n_test']} "
          f"L={info['length']} classes={info['classes']}")
    return info


if __name__ == "__main__":
    names = sys.argv[1:] or list(DATASETS)
    rows, failed = [], []
    for n in names:
        try:
            rows.append(download(n))
        except Exception as e:
            print(f"  !! {n} failed: {e}")
            failed.append(n)
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(OUT_ROOT, "SUMMARY.csv"), index=False)
    print(f"\nDone: {len(rows)} ok, {len(failed)} failed {failed if failed else ''}")
    print(f"Files in ./{OUT_ROOT}/<Name>/<Name>_TRAIN.tsv / _TEST.tsv")
