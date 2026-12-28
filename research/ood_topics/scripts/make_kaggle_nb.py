"""Assemble erp-graph/kaggle/erp_ood_deep_check.ipynb from nb_body.py + inlined project modules.
Usage: python -I make_kaggle_nb.py"""
import os, json, re
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(H, "..", "..", ".."))
TB = os.path.join(ROOT, "research", "trackB_carepd")
SRC = [os.path.join(TB, "safe_pickle.py"), os.path.join(TB, "smpl_fk.py"), os.path.join(TB, "pd_concepts.py"), os.path.join(ROOT, "erp_graph", "erp.py")]
def clean(path):
    out = []
    for line in open(path).read().split("\n"):
        if line.startswith("if __name__"): break
        if line.startswith("from __future__") or line.startswith("sys.path") or re.match(r"from (smpl_fk|safe_pickle|pd_concepts) import", line): continue
        if line.strip() == "import os, sys": continue
        out.append(line)
    return f"# ---- inlined from {os.path.relpath(path, ROOT)} ----\n" + "\n".join(out).rstrip() + "\n"
body = open(os.path.join(H, "nb_body.py")).read().replace("#<<INLINE>>", "\n".join(clean(p) for p in SRC))
open(os.path.join(H, "erp_ood_deep_check.py"), "w").write(body)
cells = []
for chunk in re.split(r"^# %%", body, flags=re.M)[1:]:
    if chunk.startswith(" [markdown]"):
        txt = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in chunk.split("\n")[1:]).strip()
        cells.append({"cell_type": "markdown", "metadata": {}, "source": txt})
    else:
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": chunk.split("\n", 1)[1].strip("\n")})
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}, "kaggle": {"accelerator": "gpu", "isInternetEnabled": True}}, "nbformat": 4, "nbformat_minor": 5}
dst = os.path.join(ROOT, "kaggle", "erp_ood_deep_check.ipynb"); json.dump(nb, open(dst, "w"), indent=1); print("wrote", dst, len(cells), "cells")
