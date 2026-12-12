# BiSPM: Evaluating behavioral probes for model recovery in associative interference

Behzad Sadri · Research companion · Prediction reconstruction, version 0.1

This repository checks how well behavioral summaries distinguish seven simulated model families. It includes saved predictions for 17,920 heterogeneous datasets and 17,920 homogeneous datasets. It does not contain human participant records.

## Quick start

From the extracted folder, with Python 3 and NumPy installed:

```sh
python3 verify.py
python3 reproduce.py
```

The first command checks file integrity. The second reconstructs scores from predictions without training or network access. See expected.txt for reference output. For scientific environment pins see frozen/requirements.lock.

## Interpretation

The primary joint predictor reduced log loss by 43.64% and retained 68.74% of the benchmark gain (conditional 95% interval 64.03–72.89%). It missed the specified 70% point criterion. The homogeneous sensitivity analysis does not replace the primary result. No human mechanism is inferred.

## Scope and provenance

The original 33 files are preserved. The historical README is now original/README.md; DRAFT_SHA256.json refers to its previous location. SHA256.json covers this release except itself. The historical scripts outside the quick start depend on additional files. This is not the complete simulator or a refitting workflow. No release license has been assigned.


source/{heterogeneous,homogeneous}: primary and sensitivity sets. Each predictions.npz array has 17,920 rows aligned to ROW_KEYS.json [model, shared draw, repeat] and seven probability columns ordered by frozen/config.json models. FOLDS_USED maps canonical draw to outer test fold. Confusion matrices have true classes in rows. MODE_COMPLETE records upstream hashes including files outside this subset. RESULT contains the original decision. The package manifest covers included files only.
reproduce.py checks upstream prediction, key, fold and score hashes, complete keys, probabilities, losses and retention intervals. For each feature set it reports loss then accuracy. The 5,000 paired draws resample canonical groups (all classes and repeats together); seed 505003 for retention and broader comparisons, 20261011 for leave-one-family-out intervals. SD omits C10, SC10 omits D, DC10 omits S. Predictions are fixed, not refitted. The logistic-only broader and nonlinear joint comparisons are descriptive; they never replace the primary rule.
postgate/ANALYSIS.json records benchmark choices under modes → mode → choices → benchmark. regions/ANALYSIS.json contains aggregate results only. display/ provides plotting data and tables. The historical scripts in these folders require the original directory layouts and additional inputs and are provided for inspection only. frozen/ and recovery_source/ contain selected source snapshots, not executable end-to-end packages. Do not substitute the original evaluator for the numerical recovery implementation.

