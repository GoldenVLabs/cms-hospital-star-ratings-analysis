# CMS Hospital Star Ratings: Type, Ownership, and Emergency Services

This project asks whether hospital type, ownership, and emergency-services availability are associated with a high CMS overall star rating (4 or 5 stars). Using the public [CMS Hospital General Information](https://data.cms.gov/provider-data/dataset/xubh-q36u) dataset, I modeled 3,166 rated U.S. hospitals with chi-square tests and logistic regression. After adjustment, VA hospitals had substantially higher odds of a high rating than otherwise similar voluntary nonprofit private acute care hospitals with an emergency department. Proprietary, hospital-district, and local-government hospitals had lower odds. The associations were statistically significant, but the model's predictive power was modest. This is observational evidence of association, not a causal claim.

This was the capstone project for my B.S. in Data Analytics at Western Governors University (WGU course D502; Tasks 2 and 3 passed in November–December 2026).

## Research question

Does hospital type, ownership, and emergency services availability relate to a high CMS overall star rating (4–5 stars)?

The confirmatory test was a likelihood-ratio test of the full logistic model against an intercept-only model (H0: all predictor coefficients are 0; α = 0.05). The outcome is `high_rating` (overall rating 4–5 = 1, 1–3 = 0) among hospitals with a published overall rating. CMS measure-group comparison counts (mortality, safety, readmission, patient experience, timely care) were not used as predictors.

## Data

- **Source:** CMS Hospital General Information (`xubh-q36u`), a public-domain U.S. government dataset. [Dataset page](https://data.cms.gov/provider-data/dataset/xubh-q36u). This project does not imply CMS endorsement.
- **Extract used:** official download, November 16, 2026 (SHA-256 `ff2a82a7…f559`), 5,435 hospitals × 38 columns. The file is in `data/raw/` (~1.4 MB). Provenance, hash checks, and a comparison to an earlier extract are in `data/DATA_SOURCE.md`.
- **Modeling sample:** 3,166 hospitals with a published 1–5 star rating (1,328 high-rated, 41.95%). 2,269 unrated hospitals were excluded. No imputation.

## Methods

- **Descriptive analysis and chi-square tests** of independence for hospital type, ownership, and emergency services, with Cramér's V for effect size. Sparse ownership levels with fewer than 30 rated hospitals (Physician, Government – Federal, Tribal) were collapsed to “Other ownership.”
- **Logistic regression** of high rating on type, ownership, and emergency services. Results are reported as odds ratios with 95% confidence intervals and average marginal effects (AMEs) in percentage points. The reference profile is a voluntary nonprofit private acute care hospital with an emergency department.
- **Assumption and diagnostic checks** included dummy-variable VIFs and generalized VIFs, events-per-variable, cell counts / separation, model convergence, and a Hosmer–Lemeshow calibration check. Multicollinearity was low (max dummy VIF = 1.12). Events-per-variable was 132.8. The smallest outcome cell was 12, with no zero cells. Hosmer–Lemeshow χ² = 1.25, df = 4, p = .870.
- **Validation:** in-sample classification at a 0.5 threshold, plus a stratified 80/20 hold-out split (n = 634, random seed 42). A sensitivity analysis refit the model after excluding VA hospitals.

The main, step-by-step analysis is in `notebooks/02_full_analysis.ipynb`.

## Key results

The likelihood-ratio test rejected the null: **LR = 148.25, df = 10, p = 8.55e-27**. McFadden's pseudo-R² was **0.034**.

Five groups met the project's pre-stated practical-significance thresholds (odds ratio ≥ 1.5 or ≤ 0.67) and were statistically significant:

| Group (vs. reference) | Odds ratio (95% CI) | AME |
| --- | --- | --- |
| VA hospitals | 4.18 (2.65–6.60) | +32.7 points |
| No emergency services | 1.68 (1.19–2.36) | +12.3 points |
| Proprietary | 0.45 (0.36–0.57) | −18.1 points |
| Hospital district or authority | 0.48 (0.35–0.65) | −17.0 points |
| Local government | 0.59 (0.43–0.82) | −12.4 points |

Critical access, state government, church-affiliated nonprofit, other nonprofit, and the collapsed “Other ownership” group were not statistically significant at α = 0.05.

Unadjusted associations were also present: hospital type χ²(2) = 62.43, p < .001, Cramér's V = 0.140; ownership χ²(8) = 135.25, p < .001, V = 0.207; emergency services χ²(1) = 6.95, p = .008, V = 0.047.

A sensitivity refit excluding VA hospitals (n = 3,054) still rejected the null (LR = 86.09, df = 9, p = 9.86e-15).

![Share of rated hospitals with a 4- or 5-star CMS overall rating, by ownership](figures/fig_a_high_rating_rate_by_ownership.png)

![Adjusted odds ratios and 95% confidence intervals for a high CMS star rating](figures/fig_b_odds_ratio_forest_plot.png)

**Classification accuracy was only slightly above a majority-class baseline.** In-sample accuracy was 0.606 vs. a baseline of 0.581 (confusion matrix: TN 1,772, FP 66, FN 1,180, TP 148; sensitivity 0.111, specificity 0.964). On the hold-out set, accuracy was 0.599 vs. a baseline of 0.580. ROC AUC was 0.610 in-sample and 0.620 on the hold-out set.

## Limitations

- **Modest predictive power.** McFadden's pseudo-R² of 0.034 and AUCs near 0.61 mean the model has limited ability to rank or classify hospitals, even though several coefficients are significant. Accuracy gains over the baseline are small.
- **Low sensitivity.** At the 0.5 threshold, sensitivity was 0.111: the model rarely identified high-rated hospitals. Specificity was high (0.964) because it mostly predicted the majority class (not high-rated).
- **Observational, associational evidence only.** Hospital type, ownership, and emergency services may correlate with unmeasured factors such as case mix, resources, reporting, or how the CMS rating is constructed. The results should not be read as causal.
- **Dichotomized outcome and selection.** The 5-level star rating was collapsed to high (4–5) vs. not high (1–3). Hospitals without a published rating (2,269 of 5,435) were excluded, and the unrated share is uneven (for example, 84.0% of hospitals without an ER were unrated, vs. 33.0% of hospitals with an ER).

## Repository structure

```text
data/raw/                 Official CMS CSV used for modeling (~1.4 MB)
data/archive/             Earlier proxy fetch, retained for provenance
data/DATA_SOURCE.md       Identifiers, download notes, and hash checks
notebooks/02_full_analysis.ipynb    Main analysis (Tasks 2 and 3)
notebooks/01_data_check_and_first_model.ipynb    First pass and data check
reports/                  Tables, diagnostics, and results_summary.md
figures/                  Final figures used in the paper and this README
scripts/build_02_notebook.py        Builds the main notebook
requirements.txt          Pinned Python dependencies
```

## How to reproduce

Run the notebooks from the repository root or from `notebooks/`. Paths are resolved relative to the repo, not a machine-specific location.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/02_full_analysis.ipynb
```

To re-execute without the browser:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_check_and_first_model.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_full_analysis.ipynb
```

Notebook 01 can optionally compare this extract with an earlier Udacity project file if `GoldenVLabs/cms-hospital-quality-ml` is cloned as a sibling folder. That comparison is not required, and the Udacity file is not used for modeling.

Generated tables are written to `reports/`; figures to `figures/`. A concise numeric summary is in `reports/results_summary.md`. The official raw CMS file in `data/raw/` is not modified.

## Author

Christopher Vancura, RPSGT. About 20 years in healthcare, including a former role as clinical manager of sleep and pulmonology at Kaiser Permanente. This repository is the WGU B.S. Data Analytics capstone analysis described above. It is a new project, separate from the earlier exploratory work in `GoldenVLabs/cms-hospital-quality-ml`.
