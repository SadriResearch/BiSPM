# Model recovery in associative interference | Behzad Sadri
Private deposit draft. Scope: reconstruction from saved predictions, not full simulation or fitting. No license has yet been assigned. No public deposit or preregistration is asserted.

## Reproduce the reported prediction checks
Unzip, change to the directory containing this README, and run:
    python3 reproduce.py
Only Python and NumPy are needed. Reconstruction tested on Python 3.12.16 / NumPy 2.3.5. This read-only environment is distinct from the original pinned scientific environment (Mac arm64, Python 3.10.10; frozen/requirements.lock). Compare with expected.txt numerically, allowing rounding. No external data downloads or training required.

## What the files mean
source/{heterogeneous,homogeneous}: primary and sensitivity sets. Each predictions.npz array has 17,920 rows aligned to ROW_KEYS.json [model, shared draw, repeat] and seven probability columns ordered by frozen/config.json models. FOLDS_USED maps canonical draw to outer test fold. Confusion matrices have true classes in rows. MODE_COMPLETE records upstream hashes including files outside this subset. RESULT contains the original decision. The package manifest covers included files only.
reproduce.py checks upstream prediction, key, fold and score hashes, complete keys, probabilities, losses and retention intervals. For each feature set it reports loss then accuracy. The 5,000 paired draws resample canonical groups (all classes and repeats together); seed 505003 for retention and broader comparisons, 20261011 for leave-one-family-out intervals. SD omits C10, SC10 omits D, DC10 omits S. Predictions are fixed, not refitted. The logistic-only broader and nonlinear joint comparisons are descriptive; they never replace the primary rule.
postgate/ANALYSIS.json records benchmark choices under modes → mode → choices → benchmark. regions/ANALYSIS.json contains aggregate results only. display/ provides plotting data and tables. The historical scripts in these folders require the original directory layouts and additional inputs and are provided for inspection only. frozen/ and recovery_source/ contain selected source snapshots, not executable end-to-end packages. Do not substitute the original evaluator for the numerical recovery implementation.

## Before release
Add the full generation and recovery entry points, tests and environment records, complete fit audits, validity records, and indexed region/window inputs or tested regeneration instructions. Preserve original hashes separately from any redactions. Review rights and select licenses. Verify the public archive in a clean environment and replace draft status with the actual persistent link.
