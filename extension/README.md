# BiSPM | Saved-output analysis extension 0.2

Add this folder alongside source/, postgate/ and regions/ in the original repository. It extends the original README: both historical descriptive analyses can now be replayed. From the repository root with Python 3 and NumPy:

    python3 verify.py
    python3 reproduce.py
    python3 extension/audit.py

The last command verifies 20 mode files against the original recovery manifest, combining source/ with records.zip. Leave that ZIP intact. Allow 1 GB free temporary space. The two original analysis scripts run in a temporary directory using a derived manifest limited to those 20 records. The comparison checks both provenance hashes separately, excludes environment metadata, and compares numerical results with relative tolerance 1e-10 and absolute tolerance 1e-12. No simulations, classifier fitting or updates to the original records occur.

The original manifest also lists COMPLETE.json, F1.json and FIT_TELEMETRY.jsonl. Those three administrative records were verified privately and are not distributed. The private review also matched the V1 completion record to its attempt and all 141 reported F0 hashes to the approved list (127 directly rehashed; 14 document hashes supplied by the author). This does not verify every raw simulation unit.

Pipeline contains 51 historical Python files for inspection, not a standalone rerun environment. The retained fraction was 68.74%, below the 70% criterion. Both supplementary analyses are descriptive. No eligibility decision changes.
