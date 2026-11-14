# Legacy experiments

These files preserve Adem's original work. The main pipeline uses
`pipeline/preprocess.py` and `pipeline/` instead.

- `standardizeAMASS.py` includes raw-parameter downsampling, 30-second clips and
  grouping by rounded shape coefficients. Its interactive `main()` builds an
  identity dictionary; it does not call the window generator. Its zero-phase
  filtering and identity grouping require adaptation for forecasting and reviewed
  person-disjoint splits. It contains a machine-specific Windows input path.
- `testIdentityDict.py` is a manual inspection script with a Windows pickle path,
  not an automated test. If needed, configure its path and run it from the root
  as `python -m legacy.testIdentityDict` with a trusted identity dictionary.

The historical **14-landmark HDM05** workflow is maintained separately under
`visualization/hdm05/` for its existing plots; it is not the 22-joint training exporter.
