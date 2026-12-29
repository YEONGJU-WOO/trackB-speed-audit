# Is it Parkinson's or is it slow walking? Code for the concept audit and explainable deferral

Code for the paper "Is It Parkinson's or Is It Slow Walking? A Model-Agnostic Concept Audit and Explainable Deferral for Gait-Severity Models" (KDD 2027, AI for Sciences track).

The audit takes any gait-severity predictor's out-of-fold outputs and reports how much of the output walking speed explains, whether the output carries information about the clinical score beyond speed, and which cases to defer to a clinician with a concept-level reason. Everything here runs on public data (CARE-PD). The clinical cohort used in the paper cannot be shared; the scripts that were run on it inside the hospital are in `lab/`.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10 or later. The deep encoders need a GPU (we used one free Kaggle session per encoder); everything else runs on a laptop CPU.

## Data

- **CARE-PD** (Hugging Face dataset `vida-adl/CARE-PD`): the files `Canonicalized_SMPL_pickles/<cohort>_canonical.pkl` for BMCLab, PD-GaM, T-SDU-PD, 3DGait and DNE, and the official participant splits under `folds/UPDRS_Datasets/`. Put them under `data/care-pd/` or pass the paths on the command line.
- **CARE-PD benchmark code** (`github.com/TaatiTeam/CARE-PD`, commit `9bc22b0`): model definitions and tuned hyper-parameters for the encoders. The notebooks clone it.
- **Pretrained encoders**: MotionBERT from the authors' Hugging Face repo (`walterzhu/MotionBERT`, MB_release); POTR and MotionAGFormer-S from the CARE-PD checkpoint bundle (Google Drive link in the CARE-PD repo). The notebooks download them.
- **E-LC** (only for the cross-cohort check of the anomaly detectors, §8): straight-walk segments from the public Emory dataset, see the paper.

Pickles are read with a restricted loader (`research/trackB_carepd/safe_pickle.py`) that only accepts numpy arrays.

## What produces what

| Paper | Script | Command (from the repository root) |
|---|---|---|
| Joints and concepts per walk | `research/trackB_carepd/extract_carepd.py` | `python -I research/trackB_carepd/extract_carepd.py data/care-pd/Canonicalized_SMPL_pickles out/carepd` (and once more with `DNE` for `out/carepd_dne`) |
| Table 1, levodopa check | `research/trackB_carepd/checkpoint_b1.py` | `python -I research/trackB_carepd/checkpoint_b1.py out/carepd/records.json out/b1.json` |
| Table 2, speed-only rows | `research/trackB_carepd/carepd_benchmark_protocol.py` | `python -I research/trackB_carepd/carepd_benchmark_protocol.py out/carepd data/care-pd/folds/UPDRS_Datasets out/speed_only.json` |
| Table 2, encoder rows; encoder outputs for the audit | `kaggle/trackB_deep_encoders.ipynb` (MotionBERT, POTR), `kaggle/trackB_magf2_potr_ft.ipynb` (MotionAGFormer with the benchmark's mirrored joint order, and POTR fine-tuned end to end on the 6-fold splits) | Kaggle, GPU and internet on, Run All; output `preds_<model>.csv`, `preds_potr_ft.csv`, `heads_<model>.npz`. `kaggle/trackB_motionagformer.ipynb` builds the same MotionAGFormer run without fine-tuning |
| Table 3, Table 4, Figure 1 | `research/trackB_paper/audit/audit.py` | `python -I research/trackB_paper/audit/audit.py --records out/carepd/records.json --folds_dir data/care-pd/folds/UPDRS_Datasets --baselines --preds preds_motionbert.csv preds_potr.csv preds_motionagformer.csv preds_potr_ft.csv --out out/audit_6fold.json` (add `--protocol lodo` for LODO), then `RESEARCH_DIR=... python paper/make_figs.py` |
| §6 slowing direction, Figure 2 | `research/coordination_subtypes/` | `extract_units.py` and `ts_extract.py` on `out/carepd` and `out/carepd_dne`, then `angles.py` (analyses A–G) and `g_confirm.py` (pre-registered confirmation) |
| §8 per-case explanations, Figure 3 | `research/ood_topics/scripts/percase.py`, `percase_fig.py` | `python -I research/ood_topics/scripts/percase.py out/carepd out/carepd_dne out/percase` |
| §8 deep anomaly detectors | `kaggle/erp_ood_deep_check_x4.ipynb` (E6), `research/ood_topics/scripts/twosided.py` (E8), `deep_valid.py` with `tf_model.py` (E9, E10, E11), `e11_summary.py` | `CAREPD_DIR=data/care-pd/Canonicalized_SMPL_pickles python -I research/ood_topics/scripts/deep_valid.py research/ood_topics/scripts/erp_ood_deep_check.py out/e9.json` |
| §3 speed proxy for frontal video | `research/trackB_paper/proxy_check/proxy_check.py` | `python -I research/trackB_paper/proxy_check/proxy_check.py out/carepd out/proxy_check.json` |
| §9 why MotionBERT did not transfer (post hoc) | `research/trackB_paper/posthoc_transfer/domain_shift.py`, `analyze.py` | set `CAREPD_PKL`, `CAREPD_REPO`, `MOTIONBERT_WEIGHTS`, then run both |
| Self-test on synthetic walks with known answers | `research/trackB_carepd/synth_test.py` | `python -I research/trackB_carepd/synth_test.py` |

## Clinical cohort scripts (`lab/`)

These ran on a computer inside the hospital; no video or per-person data left it. They are included so that the clinical analysis can be repeated on another cohort.

1. `video_to_walks.py`: phone video to MediaPipe Pose landmarks and straight walking segments, with the speed proxy from `speed_proxies.py`.
2. `apply_encoders_lab.py`: applies the frozen encoders with the heads exported by the notebooks (`heads_<model>.npz`), resampling to 30 fps.
3. `pd_only_check.py`: the pre-registered checks R1–R4 (rules and the sentence to report for each outcome are in its header). `lab_confirm.py` holds the PD-versus-control tests, which need a control group.
4. `compare_preds.py`: compares two prediction files (used to check that a library workaround did not change the numbers).

`get_weights.py` downloads the MotionBERT weights and the CARE-PD checkpoint bundle.

## Pre-registration

`PREREGISTRATION.md` lists every rule that was fixed before its results were seen, with dates, and the changes made later. Some script headers refer to internal plan files by name (`PLAN.md`, `PLAN_G_confirm.md`); their content is in `PREREGISTRATION.md`.

## Layout

```
erp_graph/                 relative-phase (ERP) signals and shared utilities
research/trackB_carepd/    CARE-PD loading, forward kinematics, gait concepts, speed-only baselines
research/trackB_paper/     audit, deep-encoder pipeline, speed-proxy and transfer checks
research/coordination_subtypes/   phase-resolved coordination curves and the slowing direction
research/ood_topics/scripts/      per-case explanations and the deep anomaly-detector comparison
kaggle/                    notebooks for the GPU parts
lab/                       scripts run inside the hospital on the clinical cohort
paper/                     figure script
```

## Citation

```
[SLOT: BibTeX of the paper, after acceptance]
```

## License

MIT License (see LICENSE). CARE-PD data and the encoders' pretrained weights keep their own licenses and are not redistributed here.
