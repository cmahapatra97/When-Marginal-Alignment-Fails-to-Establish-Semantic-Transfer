# Semantic transfer audit for EEG-adaptive HRI

This archive reproduces the corrected cross-dataset experiment, the offline human–robot interaction safety audit, and the strong-source identifiability counterexample reported in the manuscript. It contains no raw EEG and no robot data.

## What is frozen in this release

`results/original_run/` contains the prediction-level and summary outputs from the corrected ds007262-to-EEGMAT run (seed 42). `src/hri_safety_audit.py` derives the robot-facing action-risk and abstention analyses directly from those predictions. `src/identifiability_counterexample.py` independently demonstrates that a strong source rule can fail under a target label reversal even after covariance alignment. The released validation script checks the exact confusion matrices and participant-macro balanced accuracies before producing figures.

## Reproduce the post-hoc audit without raw EEG

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
.\run_posthoc.ps1
```

Linux or macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
chmod +x run_posthoc.sh
./run_posthoc.sh
```

The scripts write derived CSV files to `results/derived/` and PNG/PDF figures to `figures/`. The synthetic counterexample is explicitly separate from the biological analysis and is not used to estimate EEG performance.

## Rerun the complete cross-dataset EEG analysis

Download both public datasets using the links in `DATA_SOURCES.md`. From an activated environment, run:

```powershell
python .\src\cross_dataset_eegmat.py `
  --source-root "C:\path\to\ds007262" `
  --target-root "C:\path\to\eegmat" `
  --output-root "C:\path\to\results" `
  --seed 42
```

Then replace `results/original_run/` only if the new run has been independently checked. Run `src/validate_released_results.py` before using regenerated outputs in the manuscript.

## Analysis boundaries

- The source contrast is easy versus difficult arithmetic.
- The target contrast is eyes-closed rest versus serial-subtraction arithmetic.
- Target labels are never used by CORAL; they are used only for evaluation.
- The robot policy is an offline stress test: predicting the target arithmetic condition triggers a hypothetical assistance action.
- No physical or simulated robot trial was performed.
- The synthetic label-swap experiment is a formal identifiability demonstration, not an additional dataset or a baseline performance claim.
- The empirical comparison is intentionally an audit of transparent CORAL, not a state-of-the-art adaptation benchmark.

## License and citation

Code is released under the MIT License. Public datasets retain their original licenses. Cite the manuscript, the two datasets, and this versioned software archive. Update `CITATION.cff` with the final article DOI and Zenodo DOI after deposit.
