# Pre-registration and change log

Same text as Appendix A of the paper. Section numbers refer to the paper.

Each plan below was written and dated before the results it governs were computed. Later changes are listed with their date and marked as post hoc where they came after results were seen.

#### Audit of deep encoders (fixed 2026-12-20, before any deep-model result).

Predictors T1, T2, D1 (MotionBERT) and D2 (POTR) as in §4.5; a further, non-public model would be run only with its authors’ permission. Primary analysis on the official CARE-PD 6-fold participant splits, all audit regressions fitted on training folds only; LODO as a secondary analysis; one walk is one unit. Validity gate: an encoder’s 6-fold macro F1 (0–3) must be at least 0.45 in both BMCLab and PD-GaM, otherwise its audit is reported for reference only.

- A1 (primary, directional): $R^2_{\text{speed}} \ge 0.5$ in at least three of four cohorts, judged by the lower bound of the subject-bootstrap 95% CI.

- A2 (primary, two-sided): partial Spearman between output and score after residualising both on speed; pooled subject-bootstrap CI and within-cohort subject permutation $p$ (2,000), Holm across the two encoders and T2. “Information beyond speed” is written only if Holm $p < 0.05$ and the CI excludes 0.

- A3 (secondary): concept share beyond speed and unexplained share.

- A4 (primary, directional): walks in the top within-cohort tercile of concept–speed conflict have larger absolute error than the bottom tercile; subject-level permutation, one-sided, Holm across encoders.

- A5 (secondary): error rates by concept tercile.

- Deferral (primary): base confidence $1 - \max_k p_k$; conflict score as in §4.3; combined by rank average, no other weights tried; AURC and risk at 80% coverage. “Conflict helps deferral” only if $\Delta$AURC $< 0$ with a CI below 0 for at least two of T1, D1 and D2.

- Results already seen before this plan (stated at the time): accuracy of T1 and T2, the speed-residual partial correlation of arm swing, and deferral with the speed-only model. For T1 and T2 these tests are therefore confirmatory only; the new evidence is for D1 and D2.

#### Slowing direction (fixed 2026-12-20, before the three tests were run).

H1: the direction estimated in PD-GaM and T-SDU-PD reproduces in 3DGait and BMCLab (cosine, sign-flip null, 2,000 draws, one-sided). H2: the OFF-to-ON levodopa change in BMCLab points along the “faster” direction estimated without BMCLab. H3: after removing the direction, a PD–control difference remains in DNE (cluster-mass permutation, 2,000). Holm across H1–H3. The direction is reported as replicated only if H1 and H2 both pass; otherwise it is reported as exploratory. Outcome: H1 passed, H2 failed, H3 was borderline (§6), so the direction is reported as exploratory.

#### Per-case explanations (fixed 2026-12-20, before running).

Known-answer localisation passes if, for the 90 left-arm delay in both DNE and PD-GaM, the top-ranked pair is a left-arm-only pair in at least 0.70 of walks and the top-ranked limb is the left arm in at least 0.70. Within-person consistency passes if within-person agreement exceeds between-person agreement by at least 0.15 in all three patient groups; healthy controls are reported as a control. Case figures are chosen by percentile rule, with no pass or fail.

#### Deep anomaly detectors (E6 fixed 2026-12-20; E8–E11 each fixed before its run).

A deep detector is compared with the relative-phase score only if it passes a sanity check (left-arm amplitude change detected with AUROC $\ge 0.75$). “Deep detectors miss timing” is written only for detectors that pass the check, and only if their timing AUROC is at most 0.65 and at least 0.15 below the relative-phase score. The epoch increase in the E6 rerun was proposed after the criteria were set. Judging the ST-GCN detector on PD-GaM alone (E9) departs from the rule that both DNE and PD-GaM must pass the check, and is marked as such in §8.

#### CNUH walk selection (fixed 2026-12-24, before the data were opened).

One walk per participant: the OFF-medication walk with a same-visit MDS-UPDRS 3.10 rating; if no OFF walk exists, the ON walk with a same-visit rating, with the state recorded. Walks without a same-visit 3.10 rating are excluded; among several eligible walks, the earliest. Added 2026-12-28, after seeing only the folder structure and before any score: the walking video is the file whose name ends in `_2`; videos with no straight segment are excluded and counted; because there are no controls, the PD–control tests (H1–H3 of the lab protocol) are not testable and only R1–R4 are run.

#### CNUH checks R1–R4 (fixed 2026-12-21, before any CNUH data were seen).

Unit is the person (mean over walks); at least 8 people with a score, a speed and a prediction are required, else “not testable”. With $n \approx 21$ these confirm direction only, and a non-pass is written as “not shown”.

- R1: Spearman(prediction, speed). “Replicated” if $\rho \le -0.5$ and one-sided permutation $p < 0.05$ (10,000); “partial” if negative and $p < 0.05$ but $\rho > -0.5$; otherwise “not shown”.

- R2: the difference $d$ between Spearman(score, prediction) and Spearman(score, $-$speed), with person-bootstrap CI (5,000). “Model better” if the CI lower bound is above 0; “speed at least as good” if $d \le 0$; otherwise “no difference shown”.

- R3: partial Spearman of prediction and score given speed, two-sided permutation (10,000), Holm across predictors. A “beyond-speed signal” only if Holm $p < 0.05$ and $\rho > 0$.

- R4: side score from the difference of right and left hip–knee and knee–ankle phase locking; clinical side from the side-specific Part III items (clear if the difference is at least 2). “Matches” if the agreement is at least 0.70 with one-sided binomial $p < 0.05$, among at least 8 people with a clear side.

The sentence to report for each outcome was fixed with these rules.

#### Change log.

- 2026-12-20, before any deep-model result (implementation fix found in the self-test on transparent predictors): residualisation for A2 changed from one spline per cohort to one spline per (cohort, fold) group, because the former made the speed-only model look anti-informative ($\rho = -0.36$). A2 and A4 are tested at the subject level. The change in out-of-fold MAE when an encoder’s output is added to the speed model is reported as a description only.

- 2026-12-28, after the first CNUH run and before the corrected run: the lab script had fed 59–60 fps video to the encoders without resampling to 30 fps (an implementation error). Rule fixed before rerunning: the corrected 30 fps run is primary for R1–R3, and the first run is reported here with its numbers. R4 does not use encoder outputs and is unchanged. The post-hoc input-shift simulation on CARE-PD (§9) had its conditions and verdicts written before it was run.

- 2026-12-28, after the first CNUH run: R4 restricted to people with labelled side scores was added as a sensitivity analysis (post hoc).

- 2026-12-29, before its run: MotionAGFormer-S added as a third public encoder (D3) with the same validity gate, A1–A5 and deferral criteria as D1 and D2. The Holm-adjusted values already reported for D1 and D2 are kept; for D3 we report Holm across the three encoders and T2. The deferral verdict over T1, D1 and D2 is not reopened, and D3’s deferral result is described separately.

- 2026-12-29, after the first MotionAGFormer run and before the rerun: the benchmark code feeds MotionAGFormer the mirrored joint order, and our first run did not. Rule fixed before the rerun: the mirrored run is primary and the first run is reported in Appendix <a href="#app:runs" data-reference-type="ref" data-reference="app:runs">[app:runs]</a>; CNUH R1–R3 for MotionAGFormer are rerun with its new heads.

- 2026-12-29, before its run: POTR fine-tuned end to end (D2-FT) on the 6-fold splits only. The benchmark has no tuned fine-tuning setting for POTR, so we fixed one: head settings from the benchmark’s tuned POTR probe for each cohort, encoder learning rate $10^{-5}$ (the value the benchmark tuned for every encoder it fine-tuned) and encoder weight decay $3\times10^{-4}$ (the middle of its three tuned values), seed 0. Same criteria as D1 and D2; Holm across T2, MotionAGFormer and D2-FT in that run. Not used at CNUH. The question it answers arose after the frozen results were seen, so the paper presents it as an additional analysis.
