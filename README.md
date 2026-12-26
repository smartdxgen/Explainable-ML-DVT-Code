# Explainable machine learning for lower-extremity DVT classification

Research code for a retrospective case-control study of deep vein thrombosis (DVT). The analysis compares seven algorithms, examines global and individual SHAP contributions, and tests sensitivity to laterality, oversampling and the choice of symptom benchmark.

## Restricted study data

This repository contains source code only. Patient records, predictions, clinical workbooks and analysis outputs are excluded. Data access is available from the corresponding author upon reasonable request, subject to institutional approval and patient confidentiality requirements. Do not upload clinical files or generated outputs.

## Reproduction

The scripts expect the approved study workbook at `data/DVT_Barzanouni.xlsx` with its original row order and binary `DVT_Outcome`. They are specific to this study's variable names, sample size and split. Without authorized data, the full experiment cannot run.

Use a Python virtual environment (tested with Python 3.14.2 on Windows). Run these commands from the repository root in order.

```bash
python -m pip install -r requirements.txt
python code/baseline.py
python code/descriptive.py
python code/sensitivity.py
python code/summarize.py
```

The baseline generates the reference tables under `outputs/baseline/`. No separately distributed patient predictions are needed. The descriptive script reports observed values, two-sided group comparisons and Benjamini–Hochberg adjusted p-values. The sensitivity script uses five repetitions of five stratified folds on the development sample. The summary compares the variants with the locally regenerated baseline using paired bootstrap intervals on the same hold-out records.

Keep all files under `outputs/` private. The models have no external validation and should not guide individual clinical decisions.
