"""Download Rehab-Pile from the official server (same source and layout as
DeepRehabPile/datasets/get_datasets.sh and aeon's load_rehab_pile_dataset).

python -m erp_graph.download --root data/rehabpile                    # all 60
python -m erp_graph.download --root data/rehabpile --only KIMORE_reg UIPRMD_clf_bn
"""
from __future__ import annotations

import argparse
import os
import re
import urllib.request

ROOT_URL = "https://maxime-devanne.com/datasets/RehabPile/"
COLLECTIONS = ["EHE_reg", "IRDS_clf_bn", "KERAAL_clf_bn", "KERAAL_clf_mc", "KIMORE_clf_bn",
               "KIMORE_reg", "KINECAL_clf_bn", "SPHERE_clf_bn", "UCDHE_clf_bn", "UCDHE_clf_mc",
               "UIPRMD_clf_bn", "UIPRMD_reg"]


def _subdirs(url):
    html = urllib.request.urlopen(url, timeout=60).read().decode("utf-8", "ignore")
    names = re.findall(r'href="([^"?/][^"]*)/"', html)
    return [n for n in names if not n.startswith("http") and n not in ("..", ".")]


def _get(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        f.write(r.read())
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/rehabpile")
    ap.add_argument("--only", nargs="*", help="collections, e.g. KIMORE_reg, or full names like KIMORE_reg_Es1")
    a = ap.parse_args()
    for coll in COLLECTIONS:
        if a.only and not any(o == coll or o.startswith(coll + "_") for o in a.only):
            continue
        task = "classification" if "_clf_" in coll else "regression"
        for sub in _subdirs(ROOT_URL + coll + "/"):
            name = f"{coll}_{sub}"
            if a.only and coll not in a.only and name not in a.only:
                continue
            base_url = f"{ROOT_URL}{coll}/{sub}/"
            dest = os.path.join(a.root, task, name)
            _get(base_url + "info.json", os.path.join(dest, "info.json"))
            for fold in [s for s in _subdirs(base_url) if re.fullmatch(r"fold\d+", s)]:
                k = fold[4:]
                for part in ("x_train", "y_train", "x_test", "y_test"):
                    fn = f"{part}_fold{k}.npy"
                    _get(base_url + f"{fold}/{fn}", os.path.join(dest, fold, fn))
            print("ok", task, name)


if __name__ == "__main__":
    main()
