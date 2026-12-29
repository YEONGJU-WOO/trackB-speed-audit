"""Download the two public encoder weights the Kaggle run used (same sources as the notebook).
Usage: python get_weights.py <folder>   -> <folder>/latest_epoch.bin (MotionBERT), <folder>/potr_ntu.pt (POTR),
       <folder>/motionagformer-s-h36m.pth.tr (MotionAGFormer-S, if the bundle has it)
Needs: pip install huggingface_hub gdown"""
import os, sys, shutil, zipfile, subprocess

out = sys.argv[1] if len(sys.argv) > 1 else "weights"
os.makedirs(out, exist_ok=True)
from huggingface_hub import hf_hub_download
p = hf_hub_download("walterzhu/MotionBERT", "checkpoint/pretrain/MB_release/latest_epoch.bin", local_dir=out)
shutil.copy(p, os.path.join(out, "latest_epoch.bin")); print("MotionBERT:", os.path.join(out, "latest_epoch.bin"))
zp = os.path.join(out, "Pretrained_checkpoints.zip")
if not os.path.exists(zp):   # CARE-PD checkpoint bundle (Google Drive id from the CARE-PD repo)
    subprocess.run([sys.executable, "-m", "gdown", "1n-iZFKWmcy6UIQgW9YAkT4Y2DQILSIrp", "-O", zp], check=True)
with zipfile.ZipFile(zp) as z:
    name = [n for n in z.namelist() if n.endswith("pre-trained_NTU_ckpt_epoch_199_enc_80_dec_20.pt")][0]
    with z.open(name) as src, open(os.path.join(out, "potr_ntu.pt"), "wb") as dst:
        dst.write(src.read())
print("POTR:", os.path.join(out, "potr_ntu.pt"))
with zipfile.ZipFile(zp) as z:
    hits = [n for n in z.namelist() if n.endswith("motionagformer-s-h36m.pth.tr")]
    if hits:
        with z.open(hits[0]) as src, open(os.path.join(out, "motionagformer-s-h36m.pth.tr"), "wb") as dst:
            dst.write(src.read())
        print("MotionAGFormer:", os.path.join(out, "motionagformer-s-h36m.pth.tr"))
    else:   # same fallback as the Kaggle notebook: the MotionAGFormer authors' MotionAGFormer-S (Human3.6M) file
        dst = os.path.join(out, "motionagformer-s-h36m.pth.tr")
        if not os.path.exists(dst):
            subprocess.run([sys.executable, "-m", "gdown", "1DrF7WZdDvRPsH12gQm5DPXbviZ4waYFf", "-O", dst], check=True)
        print("MotionAGFormer (authors' file):", dst)
