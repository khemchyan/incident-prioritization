# Counterfactual impact-aware incident prioritization

Research artifact associated with the manuscript by Artak Khemchyan, National Polytechnic University of Armenia (ORCID 0009-0008-3271-1903). Author verification and public release are pending. This archive uses generated workloads only. No production or third-party benchmark data are included.

## Reproduction
Python 3.13 and the versions in `requirements.txt` were used. Create a virtual environment, install requirements, and run from this directory. The archived results can be audited without executing the experiments. Preserve a copy of the archived results before rerunning because scripts write outputs in place.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python audit_computing.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python experiment.py
python partial_feedback.py
python http_pilot.py
python process_http.py
python http_policy_transfer.py
python http_policy_calibrated.py
python journal_figures.py
```

The first two experiments are computational simulations. The subsequent four scripts use local HTTP sockets with generated request plans and injected faults. The first HTTP pilot runs endpoints in one process; the other three run separate service processes. The calibration follow-up depends on the output of the first HTTP transfer test, and never fits on its own test outcomes. Run on a system where local loopback ports and multiple processes are available. Measured HTTP timings vary on rerun, so exact archived timing counts and policy results are not guaranteed to reproduce bitwise. The audit script verifies the originally archived summaries, not a rerun with new timing data. The scripts do not interact with production systems.

## Study files
- `experiment.py`, `results/features_targets.csv`, `results/episodes.json`, `results/episode_metrics.csv`, `results/predictions_5min.csv`: Study A, chronological paired-feedback simulation, 1,440 episodes with 720 test episodes. Fractions are stored as values between 0 and 1, not percent. The three horizon indices correspond to 1, 5, 10 minutes.
- `partial_feedback.py`, `results/partial_feedback_*`: Study B, 1,440 new episodes, with held-out topology and one uniform randomly logged action per training episode. Candidate indices 0 through 4 in this extension refer to sorted candidate positions; index 5 denotes no restoration. Full oracle labels are included for audit, not available to the single-action fit.
- `http_pilot.py`, `results/http_pilot.csv`, `results/http_requests.csv`, `results/http_summary.json`: original measurement-only pilot. Signed net recovery = factual bad fraction minus restored bad fraction.
- `process_http.py`, `results/process_http_*`: nested-call measurement-only six-process HTTP pilot. Action -1 denotes factual/no restoration; positive IDs identify services. `n10` and `n01` are paired discordance counts.
- `http_policy_transfer.py`, `results/http_transfer_*`: 30 scenarios, transfer of a nine-feature model trained only on Study A. `rep=-1` is the distinct factual prefix; `action=-1` is no restoration. `trace` contains ordered triples [service ID, local error flag, measured local milliseconds].
- `http_policy_calibrated.py`, `results/http_calibrated_*`: 30 additional scenarios; local ridge is fitted to the previous 30 scenarios only. Same features and comparison policies as transfer test. `regret` = maximum measured impact minus chosen impact.
- `figures/`: original exploratory figures. `journal_figures/`: publication-width figures from archived data. All figures are rendered programmatically from recorded numbers or the explicit simulator topology, not generated illustrative images.
- `audit_computing.py`: reaggregates archived metrics, verifies counts and selected actions, and checks the manuscript's headline numbers. It does not constitute independent scientific validation.

## Key limitations
The simulator uses a fixed-route additive-latency model with synthetic error processes and idealized candidate sets. The HTTP applications are custom, local, and sleep/status-fault based. No independent microservice benchmark or production deployment was executed. The transfer model performed worse than error count in both real-execution policy tests. Local calibration matched error count, not surpassed it. These are essential findings, not excluded results. All studies are exploratory. Independent validation and author approval are required before submission.

## Public release
Choose a license only after verifying rights to release the artifact. The repository URL in the manuscript is a placeholder. Upload only after the author has reviewed the files. Archive a versioned release in a persistent repository if feasible and cite its DOI in the paper.

## Release Information

Version 1.0.0 — Initial release of the research reproducibility artifact.
