# Vismriti: Federated Machine Unlearning

**Client-initiated federated unlearning with cross-client voting, free / trial / frozen weight zones, and a per-client "rubber band".**

Research Project-I (CS070604), Department of Computer Science and Engineering, National Institute of Technology Patna.

- **Supervisor:** Dr. Antriksh Goswami, Assistant Professor
- **Team:** Shubham Kumar (2306217), Asad Alim (2306222), Priyanshu Kumar (2306227)
- **Report:** December 2026 (see [`report/`](report/))

> *Vismriti* (विस्मृति) means "forgetting" in Sanskrit/Hindi.

---

## Table of contents

1. [What problem does this solve?](#what-problem-does-this-solve)
2. [The Vismriti pipeline](#the-vismriti-pipeline)
3. [Repository contents](#repository-contents)
4. [Quick start (Google Colab)](#quick-start-google-colab)
5. [Notebook settings](#notebook-settings)
6. [Experiments](#experiments)
7. [Methods compared](#methods-compared)
8. [Metrics](#metrics)
9. [Output files](#output-files)
10. [Key results](#key-results)
11. [Limitations (please read)](#limitations-please-read)
12. [Reproducibility notes](#reproducibility-notes)
13. [References](#references)

---

## What problem does this solve?

In federated learning (FL), many clients train one shared model without sharing raw data. Sometimes a client later needs its influence removed, for example because:

- it leaves the federation and wants **all its data deleted** (client deletion),
- it wants **one sensitive class erased** (class deletion),
- it discovers some of its **labels were wrong** (mislabelled data).

The exact fix is to retrain from scratch on the remaining data, which is expensive in compute and communication every time a request arrives. Vismriti tries to remove the requested knowledge **without full retraining**, while protecting the accuracy of every other client and keeping communication low.

The hard parts are that (a) weights are shared, so a weight that matters for the forgotten data may matter for other clients too, and (b) the usual recovery fine-tuning after editing can pull the model back towards the original and **undo the forgetting** ("rebound").

## The Vismriti pipeline

Six stages, of which only Stage 5 is iterative:

| # | Stage | What happens |
|---|-------|--------------|
| 1 | **Base and reference training** | Train the original model θ₀ with FedAvg on all clients (40 rounds). Also train a reference model θ_ret on retained data only (gold standard, used for evaluation only). |
| 2 | **Fisher importance and candidates** | Estimate diagonal Fisher information on the forget data (F_f) and the deleting client's retained data (F_ret), using 200 samples. Rank weights by `r = F_f / (F_ret + 1e-8)` and take the **top 5% per layer** as candidates. |
| 3 | **Cross-client voting and zoning** | Every other client marks its own top 20% most important weights per layer and votes yes/no on each candidate. Candidates are split into **free** (0 votes), **frozen** (≥ 70% of clients vote yes) and **trial** (everything in between). Non-candidates are never touched. |
| 4 | **One-shot free-zone dampening** | Free-zone weights are shrunk once with the Selective Synaptic Dampening rule: `θᵢ ← θᵢ · min(λ·F_all,ᵢ / F_f,ᵢ, 1)`. |
| 5 | **Guarded trial-zone editing loop** | Up to 150 rounds on trial weights only. Each round: propose a step that lowers a forgetting loss, project it against each other client's gradient with strength set by the **rubber band**, apply a repair push for clients below their floor, then accept the step only if a **trust-region check** passes. |
| 6 | **Recovery and evaluation** | 5 FedAvg rounds on retained data, optionally with a **recovery projection** (`_rp` variants) that cuts out any drift back towards the original model. |

### The rubber band

Each remaining client k gets an accuracy floor `A⁰ₖ − tol` (default `tol = 0.03`), measured on a held-out "steer" split. Its margin is `mₖ = Acc(θ, Vₖ) − (A⁰ₖ − tol)`. The projection strength is `sₖ = min(1, exp(−mₖ/τ))` with `τ = 0.02`. Clients with a large margin are barely constrained; clients near their floor get the full conflicting component removed; clients already below their floor additionally get a repair push towards lowering their own loss.

### Forgetting losses

| Name | Loss | Variant |
|------|------|---------|
| Unlearning cross-entropy | `−log(1 − p_y + 1e-6)` | `full` (default) |
| Random label | cross-entropy to a random wrong class | `full_rl` |
| Uniform target | cross-entropy to the uniform distribution | `full_uni` |

### Trust-region check

A step is rejected (and the step size halved) if the predicted decrease in forgetting loss is non-negative, or the actual decrease is less than 25% of the predicted one. The loop stops when forget accuracy reaches the stopping level, the step becomes too small, or after 150 rounds.

---

## Repository contents

```
.
├── README.md
├── notebooks/
│   ├── vismriti_stop5pct.ipynb     # Stage-1 run: editing stops at 5% forget accuracy
│   └── vismriti_stop0p5pct.ipynb   # Stage-2 run: editing stops at 0.5% forget accuracy
└── report/
    └── Vismriti_Research_Project_I_Report.pdf
```

> Rename the files to match what you actually uploaded and adjust the tree above.

Each notebook is **self-contained**: its first cell contains the entire `fedunlearn.py` implementation as a string, writes it to disk, runs everything through `subprocess`, builds the summary tables and plots, and zips the results for download. There is no separate Python package to install.

| Notebook | Stop level | `STOP_ACC` | Output suffix | Download |
|----------|-----------|-----------|---------------|----------|
| `vismriti_stop5pct.ipynb` | 5% | `0.05` (default of `--stop_acc`) | none | `results.zip` |
| `vismriti_stop0p5pct.ipynb` | 0.5% | `0.005` | `_stop0p5` | `results_stop0.zip` |

The 0.5% notebook adds a `SUFFIX` so its output folders and summary CSVs never overwrite the 5% results.

---

## Quick start (Google Colab)

1. Open a notebook in Google Colab (replace the placeholders with your GitHub username and repo name):

   ```
   https://colab.research.google.com/github/<your-username>/<repo-name>/blob/main/notebooks/vismriti_stop5pct.ipynb
   ```

   or paste this badge into the top of the README once the repo is public:

   ```markdown
   [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<your-username>/<repo-name>/blob/main/notebooks/vismriti_stop5pct.ipynb)
   ```

2. Switch to a GPU runtime: **Runtime → Change runtime type → GPU**. The code runs on CPU too but is much slower.
3. Run all cells (**Runtime → Run all**). MNIST is downloaded automatically by `torchvision`.
4. When it finishes, the zip file downloads automatically (`results.zip` or `results_stop0.zip`).

**What the notebook does, in order**

1. Writes `fedunlearn.py`.
2. Runs a **smoke test** on synthetic data (numbers from this step are not reportable; it only checks that the code runs).
3. Runs every enabled experiment for every seed on MNIST.
4. Aggregates results into mean ± std tables and shows the plots for the first seed.
5. Zips and downloads everything.

**Runtime.** The logs show about 4 minutes per (experiment, seed) run on a Colab GPU, and the default configuration has 7 experiments × 3 seeds = 21 runs, so budget roughly 1.5 to 2 hours. For a quick check set `SEEDS = [0]`.

**Requirements.** Python 3, PyTorch, torchvision, NumPy, pandas, matplotlib. All are preinstalled on Colab. The last cell uses `!zip` and `google.colab.files`, so that cell is Colab-specific; outside Colab, remove or replace it.

---

## Notebook settings

Edit these at the top of the first cell.

| Setting | Default | Meaning |
|---------|---------|---------|
| `RUN_CLIENT_DELETE` | `True` | Experiment A: client 2 (digits 4, 5) deletes all its data |
| `RUN_TIGHT` | `True` | Experiment A again with tolerance `0.005` instead of `0.03` |
| `RUN_CLASS_DELETE` | `True` | Experiment B: client 2 forgets digit 4 |
| `OVERLAPS` | `[0.0, 0.25, 0.5]` | Fraction of digit-4 samples also held by other clients |
| `RUN_MISLABEL` | `True` | Experiment C: client 2's digit-4 images are labelled 9 |
| `MISLABEL_OVERLAP` | `0.2` | Share of the 4s moved to other clients with the correct label |
| `RUN_DIRICHLET` | `False` | Optional: forget 30% of random samples under a Dirichlet split |
| `ROUNDS` | `40` | FedAvg rounds for the original and retrained models |
| `SEEDS` | `[0, 1, 2]` | Seeds; tables report mean ± std |
| `REC_ROUNDS` | `5` | Recovery rounds after every edit |
| `STOP_ACC` | `0.005` (0.5% notebook only) | Editing stops when forget accuracy is at or below this |
| `SUFFIX` | `"_stop0p5"` (0.5% notebook only) | Appended to output folders and summary files |
| `METHODS` | all 14 | Subset of methods to run |

Useful command-line flags of the generated `fedunlearn.py` (all passed through the notebook): `--tol` (rubber-band tolerance), `--tau`, `--cand_q` (candidate fraction, 0.05), `--vote_q` (voting fraction, 0.8 i.e. top 20%), `--freeze_frac` (0.7), `--trial_rounds` (150), `--step_rel` (0.03), `--rec_rounds`, `--rec_lr`, `--ssd_alpha`, `--scrub_rounds`, `--salun_q`.

---

## Experiments

**Common setup.** MNIST, a small CNN with 108,618 weights, 5 clients with two digits each (client 0: 0,1; client 1: 2,3; client 2: 4,5; client 3: 6,7; client 4: 8,9). Client 2 is always the deleting client. Each client's data is split 90% train / 10% held out; the held-out part is halved into a **steer** split (used only by the rubber band) and a **report** split (used only for reported worst-client accuracy). The MNIST test set is used only for evaluation. All results are means over seeds 0, 1, 2.

| ID | Scenario | Details |
|----|----------|---------|
| **A** | Client deletion | Client 2 deletes all 11,263 of its images. Also run with tight tolerance `0.005` (`A_tight_margin`). |
| **B** | Class deletion with overlap | Client 2 forgets digit 4 only. 0%, 25% or 50% of its 4s are moved to other clients, so other clients keep teaching digit 4. |
| **C** | Mislabelled data | Client 2's 4,674 digit-4 images carry the wrong label 9; 20% of the 4s sit with other clients under the correct label. |

Output folders follow the pattern `results_<experiment>[<suffix>]_s<seed>/`, for example `results_B_class_overlap25_stop0p5_s1/`.

---

## Methods compared

**Vismriti variants**

| Variant | Description |
|---------|-------------|
| `full` | Free-zone dampening + guarded trial-zone editing (unlearning CE, projection, rubber band), plain FedAvg recovery |
| `full_rp` | `full` + recovery projection |
| `full_rl` | `full` with random-label forgetting loss |
| `full_rl_rp` | Random-label loss + recovery projection |
| `full_uni` | `full` with uniform-target loss |
| `full_noproj` | Trial editing with no projection (so no rubber band either) |
| `full_nostiff` | Projection always at full strength (rubber band off) |
| `free_only` | Only the one-shot free-zone dampening |

**Baselines**

| Baseline | Description |
|----------|-------------|
| `ga` | Plain gradient ascent on the forget data until the stop level |
| `client_only` | Dampen candidate weights using only the deleting client's data, no voting (needs retained data, so it is skipped in Experiment A) |
| `fedosd_lite` | Simplified FedOSD: step loop over **all** weights with projection against every client, but no voting, rubber band or step check |
| `salun` | SalUn: edit the 50% of weights with the largest forget gradient using random labels and the step check |
| `scrub` | Federated SCRUB: 8 alternations of a forget "max" step and a distillation "min" step |
| `ssd` | Selective Synaptic Dampening: shrink weights whose forget Fisher exceeds 5× the reference |

Reference rows `original` (trained on everything) and `retrained` (trained without the forget data) appear in every table.

---

## Metrics

| Metric | Meaning |
|--------|---------|
| `forget_acc` | Accuracy on the deleting client's forget training samples, **after** recovery (lower = forgot more, compare to `retrained`) |
| `forget_test_acc` | Accuracy on test images of the forgotten class(es) |
| `retain_test_acc` | Test accuracy on the remaining digits |
| `worst_client_acc` | Lowest accuracy among the other clients on their held-out report split |
| `pre_forget_acc` | Forget accuracy right after the edit, before recovery |
| `rebound` | Forget accuracy after recovery minus `pre_forget_acc`; positive means recovery undid some forgetting |
| `edit_mb` / `rec_mb` / `comm_mb_est` | Estimated communication of the edit phase / the recovery phase / total |
| `time_s` | Wall-clock time on a single GPU |
| `w_dist` | L2 distance of the final weights to the retrained model |
| `mia_auc` | Membership-inference AUC (stayed ≈ 0.5 for every model, so it is **not informative** here) |

Communication is **estimated** from the number of values sent, not measured on a real network.

---

## Output files

Per run (`results_<tag>_s<seed>/`):

- `results.csv`: one row per method with all metrics
- `relearning_curves.csv`: forget-set accuracy while fine-tuning on a few related samples
- `accuracy_bars.png`, `forget_vs_bytes.png`, `per_class_heatmap.png`, `relearning.png`
- `original.pt`, `retrained.pt`: model weights

Aggregated (project root): `summary_<tag>[<suffix>].csv` with mean ± std over seeds. The final cell zips all of these.

---

## Key results

All numbers are means over 3 seeds on MNIST. Full tables with standard deviations are in the report and in the `summary_*.csv` files.

### Experiment A: client deletion (forget accuracy after recovery; lower is better, retrained = 0.000)

| Method | Forget acc (5% stop) | Forget acc (0.5% stop) | Retain acc | Worst client | Edit MB (5% / 0.5%) | Total MB (5% stop) |
|--------|------|------|------|------|------|------|
| original | 0.971 | 0.971 | 0.966 | 0.914 | n/a | 173.8 |
| retrained | 0.000 | 0.000 | 0.977 | 0.950 | n/a | 139.0 |
| **full** | 0.052 | 0.008 | 0.978 | 0.957 / 0.959 | 1.96 / 2.53 | 19.3 |
| **full_rl** | 0.009 | 0.002 | 0.977 / 0.975 | 0.960 / 0.963 | 6.11 / 9.02 | 23.5 |
| simplified FedOSD | 0.000 | 0.000 | 0.977 | 0.961 | 8.69 / 8.69 | 26.1 |
| SCRUB | 0.004 | 0.000 | 0.961 / 0.950 | 0.933 / 0.917 | 31.57 / 32.44 | 49.0 |
| SalUn | 0.049 | 0.013 | 0.978 | 0.964 / 0.959 | 1.01 / 2.61 | 18.4 |
| gradient ascent | 0.063 | 0.012 | 0.968 / 0.962 | 0.939 / 0.933 | 0.43 | 17.8 |
| SSD | 0.394 | 0.394 | 0.978 | 0.957 | 0.43 | 17.8 |
| free_only | 0.608 | 0.608 | 0.978 | 0.958 | 0.02 | 17.4 |

### Headline findings (as reported honestly in the report)

- **Cost:** `full` reaches ~5% forget accuracy with about **19 MB** total communication and ~9 s, versus **139 MB** and ~49 s for retraining (roughly 7× less communication). About 17.4 MB of the 19.3 MB is the 5 recovery rounds; the edit itself is ~2 MB.
- **Forgetting quality:** Vismriti is **not** better than simplified FedOSD at forgetting (0.000 vs 0.052 / 0.008). Its advantage is **lower edit communication** (about 4.4× less than FedOSD-lite in Experiment A, 1.96 vs 8.69 MB) because voting restricts edits to roughly 1,750 trial weights instead of all 108,618.
- **Best variant:** `full_rl` forgets best among Vismriti variants (0.009 / 0.002) at higher edit cost (6 to 9 MB, varying a lot between seeds); `full` is the cheaper default.
- **Rebound:** gradient ascent looks perfect right after editing (0.006) but ends at 0.063 after recovery with very high seed variance. Recovery projection (`_rp`) made **no clear difference**; its effect is within seed-to-seed variation.
- **Zones matter:** `free_only` alone only reaches 0.608, so the trial-zone edit is needed.
- **SCRUB** forgets fully but costs ~32 MB for the edit and lowers retain and worst-client accuracy. **SSD** under-forgets in client deletion.

### Experiment B: class deletion with overlap

- At **0% overlap**, `full` reaches 0.022 (5% stop) and 0.003 (0.5% stop) forget accuracy with 0.79 to 0.92 MB edit communication. It is not the best here: gradient ascent, SSD and SCRUB reach about 0.000 to 0.002, some at lower cost. Client-only dampening is unstable (one seed stalled at 0.358).
- At **25% and 50% overlap**, every method, including the retrained reference, ends near 0.99 on digit 4, because other clients keep teaching the class during recovery. **These settings cannot rank the methods**; they show that "zero accuracy" is the wrong target when data overlaps, and the retrained model is the right reference.
- Right after editing (before recovery), the rubber band sits between the two extremes: no projection forgets digit 4 (≈ 0.04) but harms other clients; full-strength projection protects digit 4 (0.80 to 0.89); the rubber band is in between (0.047 at 25%, 0.387 at 50%).

### Experiment C: mislabelled data: inconclusive

The original model **never learned the wrong label** (only 0.5% of the mislabelled 4s were predicted as 9, similar to the retrained model's 0.3%), probably because FedAvg averaging let the four correct clients outweigh the faulty one. With no wrong behaviour to correct, this experiment says nothing about mislabel remediation. The notebook prints a warning when this happens. SSD did lower the wrong predictions (0.1%) but cut worst-client accuracy to 0.879.

---

## Limitations (please read)

- Everything is **simulated on one machine**; communication is estimated, and times are single-GPU times, not network times.
- Results are **MNIST only**, 5 clients, 3 seeds. Many differences between Vismriti variants are smaller than seed-to-seed variation (e.g. projection vs. no projection, rubber band vs. full-strength projection, recovery projection on/off in Experiment A). The rubber band's effect is only clearly visible in the overlap setting before recovery. Client margins were not logged, so how close clients came to their floors is unknown.
- The deleting client is assumed to still hold its forget data when it makes the request.
- Projection needs each client's gradient and accuracy separately, so plain **secure aggregation cannot be used** with it. Clients are handled one after another, so a later projection can partly undo an earlier one.
- The membership-inference test is uninformative (≈ 0.5 for all models, including the original).
- Experiment C did not test what it was meant to test (see above).
- In `client_only`, Experiment A is skipped because the deleting client has no retained data.

**Future work:** more stopping levels, other candidate/voting fractions (they set the zone sizes), and a teacher-student recovery stage in place of recovery projection.

---

## Reproducibility notes

- RNGs (`torch` and `random`) are reseeded at the start of **every method**, so edit phases are comparable across variants.
- cuDNN is set to deterministic mode, so the same seed gives the same base model across runs (this is why `A_client_delete` and `A_tight_margin` start from identical models).
- Even so, GPU model and library versions can change numbers slightly; expect small differences from the reported values.
- Communication estimates count only clients that actually hold data (4 in client-deletion runs, 5 otherwise).
- The synthetic-data smoke test is for checking the code only; **do not report its numbers**.

---

## References

1. L. Bourtoule et al., "Machine Unlearning" (SISA), IEEE S&P, 2021.
2. A. Golatkar, A. Achille, S. Soatto, "Eternal Sunshine of the Spotless Net," CVPR, 2020.
3. H. B. McMahan et al., "Communication-Efficient Learning of Deep Networks from Decentralized Data" (FedAvg), AISTATS, 2017.
4. G. Liu et al., "FedEraser," IEEE/ACM IWQoS, 2021.
5. C. Wu, S. Zhu, P. Mitra, "Federated Unlearning with Knowledge Distillation," arXiv:2201.09441, 2022.
6. M. Kurmanji et al., "Towards Unbounded Machine Unlearning" (SCRUB), NeurIPS, 2023.
7. J. Foster, S. Schoepf, A. Brintrup, "Fast Machine Unlearning Without Retraining Through Selective Synaptic Dampening" (SSD), AAAI, 2024.
8. C. Fan et al., "SalUn," ICLR, 2024.
9. T. T. Nguyen et al., "A Survey of Machine Unlearning," arXiv:2209.02299, 2022.
10. Z. Pan et al., "Federated Unlearning with Gradient Descent and Conflict Mitigation" (FedOSD), AAAI, 2025.
11. J. Kirkpatrick et al., "Overcoming Catastrophic Forgetting in Neural Networks" (EWC), PNAS, 2017.
12. D. Lopez-Paz, M. Ranzato, "Gradient Episodic Memory for Continual Learning," NeurIPS, 2017.
13. T. Yu et al., "Gradient Surgery for Multi-Task Learning" (PCGrad), NeurIPS, 2020.

---

## Citation

If you use this work, please cite the report:

```
S. Kumar, A. Alim, P. Kumar. "Vismriti: Federated Machine Unlearning."
Research Project-I (CS070604) Report, Department of CSE, NIT Patna, December 2026.
Supervisor: Dr. Antriksh Goswami.
```

## License

Add a license file (for example MIT) before making the repository public, or state "All rights reserved" if you prefer.
