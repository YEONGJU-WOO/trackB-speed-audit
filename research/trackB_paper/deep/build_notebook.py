"""Build the Kaggle notebook kaggle/trackB_deep_encoders.ipynb (+ .zip) from the project sources.
Usage: python -I build_notebook.py"""
import os, json, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))           # erp-graph/
SRC_B = os.path.join(ROOT, "research", "trackB_carepd")
OUT_NB = os.path.join(ROOT, "kaggle", os.environ.get("NB_NAME", "trackB_deep_encoders.ipynb"))


def strip_main(path):
    s = open(path).read()
    i = s.find('\nif __name__ == "__main__":')
    return s if i < 0 else s[:i] + "\n"


def lib_part(path):
    s = strip_main(path)
    i = s.find("# ----------------------------------------------------------------------------- CLI")
    return s if i < 0 else s[:i]


def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t}


INTRO = """# Track B: public CARE-PD benchmark encoders (MotionBERT, POTR, MotionAGFormer) -> per-walk predictions for the audit
Settings: Accelerator **GPU** (T4 or P100), **Internet on**. Then Run All. For a quick code check first, set `SMOKE = True` in the next cell.

What it does
1. Downloads the public CARE-PD SMPL pickles (Hugging Face `vida-adl/CARE-PD`, 4 cohorts with UPDRS gait scores, about 270 MB) and the CARE-PD benchmark code (GitHub, pinned commit).
2. Pretrained weights: MotionBERT from the authors' Hugging Face repo (`walterzhu/MotionBERT`, MB_release); POTR and MotionAGFormer-S (Human3.6M) from the CARE-PD checkpoint bundle (Google Drive link in the CARE-PD repo, via `gdown`); if MotionAGFormer is missing there, the authors' own Google Drive file for MotionAGFormer-S (Human3.6M) is used. The run stops if fewer than 90% of the encoder's tensors load.
3. As in the CARE-PD benchmark: frozen encoder + linear classifier, the repo's tuned hyper-parameters, official 6-fold and LOSO participant splits, and LODO.
4. Saves final linear heads trained on all 4 cohorts (`heads_<model>.npz`, for applying the encoders to new data such as a held-out clinical cohort). To export only the heads, set `PROTOCOLS = []`.
5. Saves per-walk class probabilities for every protocol: `preds_<model>.csv`, plus `deep_report.json` (F1 per cohort, weights used, deviations from CARE-PD). Output tab -> download `trackB_deep_results.zip`.

The audit itself (speed share, beyond-speed validity, deferral) runs afterwards on CPU from these files."""

CONFIG = '''import os, sys, json, time, subprocess, zipfile, numpy as np
# ---- edit if needed ----
SMOKE = False                      # True: 24 walks per cohort, 2 epochs, random POTR weights allowed (code check only)
MODELS = MODELS_DEFAULT                # e.g. ["motionbert", "potr", "motionagformer"]
PROTOCOLS = ["6fold", "loso", "lodo"]
N_AUG = 4                          # precomputed augmented copies per clip (plus the original)
FINETUNE = FINETUNE_DEFAULT          # encoders to fine-tune end to end on the 6-fold splits, e.g. ["potr"]
FT_SETTINGS = {"lr_backbone": 1e-5, "wd_backbone": 3e-4}   # fixed before running (PLAN_criteria.md, 2026-12-29)
EXPORT_HEADS = True                # also save final heads trained on all 4 cohorts (to apply the encoders to new data)
LOCAL_PKL = None                   # optional: folder with *_canonical.pkl instead of downloading
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("trackB_out")
WORK = "/kaggle/tmp" if os.path.isdir("/kaggle") else os.path.abspath("trackB_tmp")
os.makedirs(OUT, exist_ok=True); os.makedirs(WORK, exist_ok=True)
import torch
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device", DEVICE, torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "")
T_START = time.time()'''

SETUP = '''# CARE-PD benchmark code (model definitions + tuned hyper-parameters), pinned commit
REPO = os.path.join(WORK, "CARE-PD")
if not os.path.isdir(REPO):
    subprocess.run(["git", "clone", "-q", "https://github.com/TaatiTeam/CARE-PD.git", REPO], check=True)
subprocess.run(["git", "-C", REPO, "checkout", "-q", CAREPD_COMMIT], check=True)
print(subprocess.run(["git", "-C", REPO, "log", "-1", "--format=%H"], capture_output=True, text=True).stdout)

from huggingface_hub import hf_hub_download
W_MB = (hf_hub_download("walterzhu/MotionBERT", "checkpoint/pretrain/MB_release/latest_epoch.bin", local_dir=WORK)
        if "motionbert" in MODELS else "")

ZIP_BUNDLE = os.path.join(WORK, "Pretrained_checkpoints.zip")
def carepd_bundle():
    if not os.path.exists(ZIP_BUNDLE):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
        subprocess.run(["gdown", "1n-iZFKWmcy6UIQgW9YAkT4Y2DQILSIrp", "-O", ZIP_BUNDLE], check=True)
    return ZIP_BUNDLE

W_MAGF = os.path.join(WORK, "motionagformer-s-h36m.pth.tr")
if "motionagformer" in MODELS and not os.path.exists(W_MAGF):
    try:
        with zipfile.ZipFile(carepd_bundle()) as z:
            name = [n for n in z.namelist() if n.endswith("motionagformer-s-h36m.pth.tr")][0]
            with z.open(name) as src, open(W_MAGF, "wb") as dst:
                dst.write(src.read())
        print("MotionAGFormer weights from the CARE-PD bundle:", name)
    except Exception as e:
        print("not in the CARE-PD bundle:", repr(e), "-> trying the MotionAGFormer authors' file")
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
            subprocess.run(["gdown", "1DrF7WZdDvRPsH12gQm5DPXbviZ4waYFf", "-O", W_MAGF], check=True)
            print("MotionAGFormer weights from the authors' Google Drive (MotionAGFormer-S, Human3.6M)")
        except Exception as e2:
            print("MotionAGFormer weight download failed:", repr(e2))
            if not SMOKE:
                MODELS = [m for m in MODELS if m != "motionagformer"]

W_POTR = os.path.join(WORK, "potr_ntu.pt")
if ("potr" in MODELS or "potr" in FINETUNE) and not os.path.exists(W_POTR):
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
        with zipfile.ZipFile(carepd_bundle()) as z:
            name = [n for n in z.namelist() if n.endswith("pre-trained_NTU_ckpt_epoch_199_enc_80_dec_20.pt")][0]
            with z.open(name) as src, open(W_POTR, "wb") as dst:
                dst.write(src.read())
        print("POTR weights:", name)
    except Exception as e:
        print("POTR weight download failed:", repr(e))
        if not SMOKE:
            print("POTR will be skipped. Re-run later, or upload the CARE-PD Pretrained_checkpoints.zip as a Kaggle dataset and point W_POTR at the .pt file.")
            MODELS = [m for m in MODELS if m != "potr"]; FINETUNE = [m for m in FINETUNE if m != "potr"]'''

DATA = '''def pkl_path(c):
    if LOCAL_PKL: return os.path.join(LOCAL_PKL, f"{c}_canonical.pkl")
    return hf_hub_download("vida-adl/CARE-PD", f"Canonicalized_SMPL_pickles/{c}_canonical.pkl", repo_type="dataset", local_dir=WORK)

def folds_dir():
    for c in COH:
        for f in (SIXFOLD[c], LOSO[c]):
            hf_hub_download("vida-adl/CARE-PD", f"folds/UPDRS_Datasets/{f}", repo_type="dataset", local_dir=WORK)
    return os.path.join(WORK, "folds", "UPDRS_Datasets")

FOLDS = folds_dir()
t0 = time.time()
W = load_walks(pkl_path, safe_load, fk, max_walks=24 if SMOKE else None)
print(len(W), "walks", f"{time.time() - t0:.0f}s")'''

RUN = '''import csv
report = {"deviations": DEVIATIONS, "carepd_commit": CAREPD_COMMIT, "smoke": SMOKE, "models": {}}
for model in MODELS:
    t0 = time.time(); X, M, widx, vidx = build_clips(W, model, 1 if SMOKE else N_AUG)
    print(f"[clips] {model} {X.shape} {X.nbytes / 1e9:.1f} GB, {time.time() - t0:.0f}s", flush=True)
    wp = {"motionbert": W_MB, "potr": W_POTR, "motionagformer": W_MAGF}[model]
    enc, src = load_encoder(model, REPO, wp, DEVICE, allow_random=SMOKE)
    t0 = time.time(); F = extract_features(enc, model, X, M, DEVICE, batch=32 if DEVICE.type == "cuda" else 8)
    t_feat = time.time() - t0; del X, enc
    if DEVICE.type == "cuda": torch.cuda.empty_cache()
    log = []; t0 = time.time()
    if EXPORT_HEADS:
        print("[heads]", export_heads(model, W, F, widx, vidx, REPO, DEVICE, os.path.join(OUT, f"heads_{model}.npz"),
                                      epochs_override=2 if SMOKE else None), flush=True)
    rows = run_protocol(model, W, F, widx, vidx, FOLDS, safe_load, REPO, DEVICE, PROTOCOLS, log,
                        epochs_override=2 if SMOKE else None)
    if rows:
        with open(os.path.join(OUT, f"preds_{model}.csv"), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    report["models"][model] = dict(weights=src, clips=int(len(M)), feature_dim=int(F.shape[-1]), feature_seconds=round(t_feat),
                                   head_seconds=round(time.time() - t0), head_runs=log, summary=summarize(rows))
    json.dump(report, open(os.path.join(OUT, "deep_report.json"), "w"), indent=1, default=str)
    print(json.dumps(report["models"][model]["summary"], indent=1)); del F
print(f"total {(time.time() - T_START) / 60:.1f} min")'''

RUN_FT = '''# End-to-end fine-tuning (encoder + linear head), official 6-fold splits only
import csv
report = json.load(open(os.path.join(OUT, "deep_report.json"))) if os.path.exists(os.path.join(OUT, "deep_report.json")) else {"models": {}}
for model in FINETUNE:
    t0 = time.time(); X, M, widx, vidx = build_clips(W, model, 1 if SMOKE else N_AUG)
    wp = {"motionbert": W_MB, "potr": W_POTR, "motionagformer": W_MAGF}[model]
    log = []
    rows = finetune_protocol(model, W, X, M, widx, vidx, FOLDS, safe_load, REPO, wp, DEVICE, log, FT_SETTINGS,
                             epochs_override=2 if SMOKE else None)
    with open(os.path.join(OUT, f"preds_{model}_ft.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    report["models"][model + "_ft"] = dict(finetune=FT_SETTINGS, runs=log, seconds=round(time.time() - t0), summary=summarize(rows))
    json.dump(report, open(os.path.join(OUT, "deep_report.json"), "w"), indent=1, default=str)
    print(json.dumps(report["models"][model + "_ft"]["summary"], indent=1)); del X
print(f"total {(time.time() - T_START) / 60:.1f} min")'''

PACK = '''with zipfile.ZipFile(os.path.join(OUT, "trackB_deep_results.zip"), "w", zipfile.ZIP_DEFLATED) as z:
    for f in os.listdir(OUT):
        if f.startswith("preds_") or f.startswith("heads_") or f == "deep_report.json":
            z.write(os.path.join(OUT, f), f)
print(sorted(os.listdir(OUT)))'''


def main():
    models_default = os.environ.get("NB_MODELS", "motionbert,potr").split(",")
    global CONFIG
    CONFIG = CONFIG.replace("MODELS_DEFAULT", json.dumps(models_default))
    ft_default = [m for m in os.environ.get("NB_FINETUNE", "").split(",") if m]
    CONFIG = CONFIG.replace("FINETUNE_DEFAULT", json.dumps(ft_default))
    lib = lib_part(os.path.join(HERE, "carepd_deep.py"))
    doc = lib.split('"""')[1]
    dev = doc.split("Known differences (all written into the output's \"deviations\" field):")[1].split("Usage")[0].strip()
    cells = [md(INTRO), code(CONFIG),
             md("## Project code, inlined (safe pickle loader, forward kinematics, encoder pipeline)"),
             code("# ---- inlined from research/trackB_carepd/safe_pickle.py ----\n" + strip_main(os.path.join(SRC_B, "safe_pickle.py"))),
             code("# ---- inlined from research/trackB_carepd/smpl_fk.py ----\n" + strip_main(os.path.join(SRC_B, "smpl_fk.py"))),
             code("# ---- inlined from research/trackB_paper/deep/carepd_deep.py ----\n" + lib + f"\nDEVIATIONS = {json.dumps(dev)}\n"),
             md("## Benchmark code and pretrained weights"), code(SETUP),
             md("## Load CARE-PD walks"), code(DATA),
             md("## Features (frozen encoders) and linear heads on every split"), code(RUN),
             md("## End-to-end fine-tuning (only for the encoders listed in FINETUNE)"), code(RUN_FT), code(PACK)]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"},
                                       "kaggle": {"accelerator": "gpu", "isInternetEnabled": True}},
          "nbformat": 4, "nbformat_minor": 5}
    json.dump(nb, open(OUT_NB, "w"), indent=1)
    readme = OUT_NB.replace(".ipynb", "_README_ko.md")
    with zipfile.ZipFile(OUT_NB.replace(".ipynb", ".zip"), "w", zipfile.ZIP_DEFLATED) as z:
        z.write(OUT_NB, os.path.basename(OUT_NB))
        if os.path.exists(readme):
            z.write(readme, os.path.basename(readme))
    print("wrote", OUT_NB)


if __name__ == "__main__":
    main()
