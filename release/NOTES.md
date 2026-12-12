# BiSPM v1.0.1 — saved-output reproducibility

Patch 1.0.1 changes the citation license field to a single software license for Zenodo compatibility and updates version references and checksums. The data license remains CC BY 4.0. Scientific files are identical to v1.0.0.

The initial release combines the verified prediction reconstruction and descriptive analysis extension. It adds citation metadata, licensing, a single set of entry instructions and release-wide checksums. No scientific data, scripts or thresholds changed relative to source commit 968b356ef0a51babd1d28b44bcafa5379849ec4b.

The original fit stopped on a convergence warning. The reported predictions come from the approved numerical recovery with a raised iteration limit. The 68.74% retention result remains below the 70% criterion.

The root SHA256.json covers every distributed file except itself. DRAFT_SHA256.json refers to original/README.md through the mapping in verify.py. The prior root README and checksum manifest are preserved under release/history; its README.md entry refers to that archived copy. Extension manifests use paths relative to their own directories. The upstream completion manifest describes the original run, not the distributed file inventory.

The package supports replay of saved predictions and both descriptive analyses. It excludes the raw simulation archive, internal approval documents and the original end-to-end execution environment. Replay does not establish that refitting would yield identical predictions.
