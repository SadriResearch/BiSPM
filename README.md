# BiSPM: Evaluating behavioral probes for model recovery in associative interference

**Behzad Sadri** · Independent researcher, Montreal, Canada · Version 1.0.1

Can three behavioral probes distinguish seven simulated mechanisms of associative interference? The joint predictor retained **68.74%** of the benchmark's improvement over standard observations. It **missed the prespecified 70% point criterion**, despite reducing log loss by 43.64% relative to standard observations.

This research companion reconstructs results from saved out-of-fold predictions. It includes simulated data only. It does not regenerate the simulations, refit classifiers or identify a mechanism in human participants.

## Reproduce the results

Download and extract the repository. From its root, use Python 3 with NumPy installed. The saved-output workflow was tested on Python 3.12.16 and NumPy 2.3.5. For a fresh environment on macOS or Linux:

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install numpy==2.3.5
```

Run in order:

```sh
python3 verify.py
python3 reproduce.py
python3 extension/audit.py
```

1. Verify the release and historical draft hashes. If a hash fails, use a fresh download before proceeding.
2. Reconstruct log losses, accuracies, confusion counts, retention intervals and ablations. Compare with [expected.txt](expected.txt); small rounding differences are possible.
3. Replay both descriptive analyses. Keep `extension/records.zip` compressed and allow 1 GB of free temporary space. Expect “postgate analysis matched” and “regions analysis matched”. See [analysis details](extension/README.md).

After dependency installation the three commands run offline. Use the root commands above; the separate historical scripts are not standalone entry points.

## Primary results

| Predictor | Mean log loss | Accuracy |
| --- | ---: | ---: |
| Standard | 0.955386 | 63.51% |
| Joint (S, D, C10) | 0.538495 | 75.94% |
| Behavioral benchmark | 0.348939 | 81.72% |

The relative reduction R divides the standard-to-joint loss difference by standard loss. Retention K divides that same difference by the standard-to-benchmark loss difference. The conditional 95% bootstrap interval for K was 64.03–72.89%. The decision used the point estimate. Homogeneous sensitivity K was 64.68%; it does not replace the primary heterogeneous result.

Each mode contains 256 base draws × 7 model families × 10 repeats = 17,920 datasets. The 5,000 paired bootstrap samples resample whole base draws with all classes and repeats together, holding predictions fixed. Seeds: 505003 for retention and 20261011 for ablation intervals. Post-gate and region analyses are exploratory.

## File guide

- [source](source): predictions, row keys, fold assignments and results by mode. Row keys are [model, shared draw, repeat]. Probability columns follow the model order in [config.json](frozen/config.json). Confusion matrices have true classes in rows. SD omits C10, SC10 omits D and DC10 omits S.
- [display](display): table and figure data. [postgate](postgate) and [regions](regions): reference analyses and scripts.
- [extension](extension): additional mode records and replay wrapper. The original recovery manifest references three administrative records omitted from distribution. The replay checks all 20 mode records.
- [frozen](frozen), [recovery_source](recovery_source) and [pipeline](extension/pipeline): historical code and environment records for inspection. The original evaluator and the numerical recovery implementation are distinct. Historical environment pins concern the original computations.
- [Release notes](release/NOTES.md): provenance, manifest boundaries and limitations. Older README files describe earlier snapshots; this root README governs this version.

## Citation and reuse

Sadri, B. BiSPM: Evaluating behavioral probes for model recovery in associative interference (version 1.0.1). Research software and simulated data. See [CITATION.cff](CITATION.cff).

Original software is licensed under [MIT](LICENSE). Simulated data, results and documentation are licensed under [CC BY 4.0](release/DATA_LICENSE.md). See the data license for file boundaries and attribution.
