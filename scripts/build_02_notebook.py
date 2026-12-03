"""Builds notebooks/02_full_analysis.ipynb (cells only; execute with nbconvert)."""
import nbformat as nbf
from pathlib import Path

cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Full analysis: Are hospital structure characteristics associated with a high CMS star rating?

**WGU B.S. Data Analytics capstone (D502) — Christopher Vancura**

This notebook is the complete, reproducible analysis behind Task 2 (proposal) and Task 3 (report). It is written to be *read*: every step starts with a short explanation of **what** we are doing and **why**.

**Research question.** Among U.S. hospitals that have a published CMS overall star rating, are hospital type, hospital ownership, and emergency-services status associated with the odds of receiving a high rating (4 or 5 stars)?

**Hypotheses (decided before modeling).**

- **H0 (null):** In a logistic regression of `high_rating` on Hospital Type, Hospital Ownership, and Emergency Services, all slope coefficients equal 0. In plain words, none of these structural characteristics is associated with the odds of a high rating.
- **HA (alternative):** At least one slope coefficient is not 0.
- **Test:** likelihood-ratio (LR) test of the full model versus an intercept-only model.
- **Significance level:** α = 0.05.

**Design rules (fixed in advance).**

- Outcome: `high_rating` = 1 if *Hospital overall rating* is 4 or 5, and 0 if it is 1, 2, or 3. Hospitals whose rating is "Not Available" are excluded (we do not invent ratings).
- Predictors: Hospital Type, Hospital Ownership, Emergency Services **only**. The measure-group columns (mortality, safety, readmission, patient experience, timely & effective care) are **not** used, because CMS builds the star rating from those same measures. Using them would be *target leakage*: the model would partly be predicting the rating from pieces of itself.
- Ownership levels with fewer than 30 rated hospitals are collapsed into "Other ownership".
- Reference (comparison) group: a voluntary non-profit (private) acute care hospital that offers emergency services.

**Steps.** 1 Load & verify → 2 Profile → 3 Clean (with a log) → 4 Describe & chi-square → 5 Check assumptions → 6 Fit model & LR test → 7 Practical significance → 8 Supplementary diagnostics → 9 Sensitivity checks → 10 Final figures → 11 Results summary.
""")

md(r"""
## Step 0. Setup

**What:** import libraries, find the project folders, and set a few constants used throughout.
**Why:** keeping paths and constants in one place makes the notebook easy to re-run and audit. `ALPHA`, the sparse-category threshold, and the practical-significance thresholds are all set *here, before any results are seen*, so they cannot be tuned to get a preferred answer.
""")
code(r"""
from pathlib import Path
import hashlib
import json
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
import statsmodels
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 60)

HERE = Path.cwd().resolve()
ROOT = HERE if (HERE / "data" / "raw").exists() else HERE.parent
RAW = ROOT / "data" / "raw" / "Hospital_General_Information.csv"
FIG = ROOT / "figures"
REP = ROOT / "reports"
FIG.mkdir(exist_ok=True)
REP.mkdir(exist_ok=True)

# ---- Pre-stated constants (set before looking at results) ----
EXPECTED_SHA256 = "ff2a82a7149975fb86348e7f901aa3bcd9f3701e8b0ecd0ab34702df193ff559"
ALPHA = 0.05                # significance level for the LR test
SPARSE_THRESHOLD = 30       # ownership levels with < 30 rated hospitals -> "Other ownership"
OR_HIGH, OR_LOW = 1.5, 0.67 # practical-significance thresholds for odds ratios
RANDOM_STATE = 42           # only used for the supplementary train/test split
FIG_DPI = 200

REF_TYPE = "Acute Care Hospitals"
REF_OWN = "Voluntary non-profit - Private"
REF_ER = "Yes"

print("Project root:", ROOT)
print("Versions -> pandas", pd.__version__, "| numpy", np.__version__,
      "| statsmodels", statsmodels.__version__, "| scipy", scipy.__version__,
      "| scikit-learn", sklearn.__version__, "| matplotlib", matplotlib.__version__)
""")

# ---------------- Step 1
md(r"""
## Step 1. Load the data and verify its fingerprint

**What:** read the CMS *Hospital General Information* file (dataset `xubh-q36u`, downloaded by Chris from data.cms.gov on Nov 16, 2026) and compute its SHA-256 hash.
**Why:** a SHA-256 hash is a fingerprint of the exact bytes in the file. If even one character changes, the hash changes. Checking it against the value recorded in `data/DATA_SOURCE.md` proves the analysis ran on the untouched official download. The notebook stops if the hash does not match.

Every column is read as text (`dtype=str`) so that pandas does not silently convert values such as ZIP codes or "Not Available".
""")
code(r"""
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

file_hash = sha256_file(RAW)
print("File:", RAW.relative_to(ROOT))
print("SHA-256 computed:", file_hash)
print("SHA-256 expected:", EXPECTED_SHA256)
assert file_hash == EXPECTED_SHA256, "Hash mismatch: the raw file is not the recorded official download."
print("Hash check: PASS")

df_raw = pd.read_csv(RAW, dtype=str)
print("Shape (rows, columns):", df_raw.shape)
""")

# ---------------- Step 2
md(r"""
## Step 2. Profile the data

**What:** look at the size of the file, the data types, how often the columns we use are missing or say "Not Available", and whether any hospital appears twice.
**Why:** before cleaning anything we need to know what is actually in the file. CMS does not leave cells blank when a value is missing; it writes the text **"Not Available"**. A normal missing-value count (`isna`) would miss those, so we count both.
""")
code(r"""
print("Rows:", df_raw.shape[0], "| Columns:", df_raw.shape[1])
print()
print("Data types as loaded (all text by design):")
print(df_raw.dtypes.value_counts().to_string())
print()

USED_COLS = ["Facility ID", "Hospital Type", "Hospital Ownership",
             "Emergency Services", "Hospital overall rating"]
profile = pd.DataFrame({
    "blank_or_NaN": df_raw[USED_COLS].isna().sum(),
    "Not Available": (df_raw[USED_COLS] == "Not Available").sum(),
    "distinct_values": df_raw[USED_COLS].nunique(),
})
profile["pct_Not_Available"] = (profile["Not Available"] / len(df_raw) * 100).round(2)
print("Missingness in the columns this analysis uses:")
print(profile.to_string())
profile.to_csv(REP / "profile_used_columns.csv")
print()

dup_ids = df_raw["Facility ID"].duplicated().sum()
dup_rows = df_raw.duplicated().sum()
print("Duplicate Facility IDs:", dup_ids)
print("Fully duplicated rows:", dup_rows)
print()
print("Hospital overall rating (raw values):")
print(df_raw["Hospital overall rating"].value_counts().sort_index().to_string())
print()
print("Rating footnote codes among hospitals whose rating is 'Not Available'"
      " (CMS footnote codes explain why no rating was published):")
na_mask = df_raw["Hospital overall rating"].eq("Not Available")
print(df_raw.loc[na_mask, "Hospital overall rating footnote"].value_counts(dropna=False).to_string())
""")
code(r"""
for col in ["Hospital Type", "Hospital Ownership", "Emergency Services"]:
    print(f"{col} (all {len(df_raw):,} hospitals):")
    print(df_raw[col].value_counts().to_string())
    print()
""")

# ---------------- Step 3
md(r"""
## Step 3. Clean the data and keep a cleaning log

**What:** (a) turn "Not Available" into a true missing value, (b) keep only hospitals with a published 1–5 star rating, (c) build the binary outcome `high_rating`, (d) apply the pre-stated sparse-category rule to ownership, and (e) handle the VA aliasing (explained in Step 5).
**Why:** evaluators look for exact counts. The log below records how many rows we started with, how many were removed at each step and why, and how many remain.

**No imputation.** We never fill in a missing rating. A hospital without a published rating has no outcome to study, so it is excluded, and Step 9 discusses the bias that creates.
""")
code(r"""
log = []
def log_step(step, description, before, after, note=""):
    log.append({"step": step, "description": description, "rows_before": before,
                "rows_removed": before - after, "rows_after": after, "note": note})

df = df_raw.copy()
n0 = len(df)
log_step("1", "Start: official CMS extract (all hospitals)", n0, n0,
         "5,435 hospitals x 38 columns; hash verified")

# (a) sentinel -> missing; (b) keep rated hospitals
df = df.replace("Not Available", np.nan)
df["rating"] = pd.to_numeric(df["Hospital overall rating"], errors="coerce")
rated = df[df["rating"].isin([1, 2, 3, 4, 5])].copy()
log_step("2", "Drop hospitals with no published overall rating ('Not Available')",
         n0, len(rated), "Excluded, not imputed")

# missing predictors in the rated sample?
n_before = len(rated)
rated = rated.dropna(subset=["Hospital Type", "Hospital Ownership", "Emergency Services"])
log_step("3", "Drop rated hospitals missing any predictor", n_before, len(rated),
         "None were missing")

# (c) outcome
rated["high_rating"] = (rated["rating"] >= 4).astype(int)
log_step("4", "Create high_rating (1 = 4-5 stars, 0 = 1-3 stars)", len(rated), len(rated),
         f"high = {int(rated['high_rating'].sum())}, not high = {int((rated['high_rating']==0).sum())}")

# (d) sparse-category rule on ownership (types checked too)
own_counts = rated["Hospital Ownership"].value_counts()
type_counts = rated["Hospital Type"].value_counts()
sparse_own = own_counts[own_counts < SPARSE_THRESHOLD]
sparse_type = type_counts[type_counts < SPARSE_THRESHOLD]
rated["ownership_grp"] = rated["Hospital Ownership"].where(
    ~rated["Hospital Ownership"].isin(sparse_own.index), "Other ownership")
rated["type_grp"] = rated["Hospital Type"]
collapse_note = "; ".join(f"{k} ({v})" for k, v in sparse_own.items())
log_step("5", f"Collapse ownership levels with < {SPARSE_THRESHOLD} rated hospitals into 'Other ownership'",
         len(rated), len(rated), f"{collapse_note} -> Other ownership ({int(sparse_own.sum())})")

# (e) VA aliasing: VA hospital type and VHA ownership are the same hospitals (verified in Step 5)
va_type = rated["Hospital Type"].eq("Acute Care - Veterans Administration")
vha_own = rated["Hospital Ownership"].eq("Veterans Health Administration")
ALIASED = bool((va_type == vha_own).all())
rated["ownership_model"] = rated["ownership_grp"]
if ALIASED:
    rated.loc[vha_own, "ownership_model"] = REF_OWN
log_step("6", "VA alias fix: VHA ownership coded to the ownership reference in the model "
         "(the VA effect is carried by the VA hospital-type term)", len(rated), len(rated),
         f"{int(vha_own.sum())} hospitals; VA type == VHA ownership: {ALIASED}")

log_step("7", "Final modeling sample", len(rated), len(rated), "No values imputed")

cleaning_log = pd.DataFrame(log)
cleaning_log.to_csv(REP / "cleaning_log.csv", index=False)
print(cleaning_log.to_string(index=False))
""")
code(r"""
collapse_table = (own_counts.rename("n_rated").to_frame()
                  .assign(collapsed=lambda t: t.index.isin(sparse_own.index),
                          model_level=lambda t: np.where(t.index.isin(sparse_own.index),
                                                         "Other ownership", t.index)))
collapse_table.index.name = "Hospital Ownership"
collapse_table.to_csv(REP / "category_collapse.csv")
print("Ownership levels in the rated sample and the collapse rule:")
print(collapse_table.to_string())
print()
print("Sparse hospital types (n < 30):", "none" if sparse_type.empty else sparse_type.to_dict())
print()
print("Imputation check: missing values in model columns of the final sample:")
print(rated[["high_rating", "type_grp", "ownership_model", "Emergency Services"]].isna().sum().to_string())
print("Values imputed: 0")
""")

# ---------------- Step 4
md(r"""
## Step 4. Descriptive tables and chi-square tests of independence

**What:** for each predictor, count the hospitals in each category and the share that are high-rated. Then run a chi-square test of independence between each predictor and `high_rating`.
**Why:** these tables show the raw patterns that the model will later test jointly. The chi-square test asks, one predictor at a time, "is the high-rating rate the same in every category?" **Cramér's V** measures *how strong* that association is on a 0–1 scale (rough guide for a 2-column table: about 0.1 small, 0.3 medium, 0.5 large).

These are **supporting** tests. The confirmatory test for the research question is the LR test in Step 6, because it tests all three predictors together while adjusting for each other.

Chi-square is computed without the Yates continuity correction so that all variables are on the same footing and Cramér's V is computed the standard way; the corrected value for the 2×2 Emergency Services table is shown too. Ownership is tested using the collapsed groups (VHA shown as its own group), with the uncollapsed version as a check.
""")
code(r"""
overall_rate = rated["high_rating"].mean()

def describe(frame, col):
    g = frame.groupby(col)["high_rating"].agg(n="size", n_high="sum")
    g["n_not_high"] = g["n"] - g["n_high"]
    g["pct_high"] = (g["n_high"] / g["n"] * 100).round(1)
    g["pct_of_sample"] = (g["n"] / len(frame) * 100).round(1)
    return g.sort_values("n", ascending=False)

desc = {
    "hospital_type": describe(rated, "type_grp"),
    "ownership": describe(rated, "ownership_grp"),
    "emergency_services": describe(rated, "Emergency Services"),
}
print(f"Rated hospitals: {len(rated):,} | high-rated: {int(rated['high_rating'].sum()):,} "
      f"({overall_rate*100:.2f}%)\n")
for name, t in desc.items():
    t.to_csv(REP / f"descriptive_{name}.csv")
    print(f"High-rating rate by {name}:")
    print(t.to_string())
    print()
""")
code(r"""
def chi_square(frame, col, label):
    tab = pd.crosstab(frame[col], frame["high_rating"])
    chi2, p, dof, exp = stats.chi2_contingency(tab, correction=False)
    n = tab.values.sum()
    v = np.sqrt(chi2 / (n * (min(tab.shape) - 1)))
    row = {"predictor": label, "chi2": chi2, "df": dof, "p_value": p, "cramers_v": v,
           "n": n, "min_expected": exp.min(), "cells_expected_lt5": int((exp < 5).sum())}
    if tab.shape == (2, 2):
        row["chi2_yates"], row["p_yates"] = stats.chi2_contingency(tab, correction=True)[:2]
    return row

chi_tab = pd.DataFrame([
    chi_square(rated, "type_grp", "Hospital Type"),
    chi_square(rated, "ownership_grp", "Hospital Ownership (collapsed, VHA separate)"),
    chi_square(rated, "Emergency Services", "Emergency Services"),
    chi_square(rated, "Hospital Ownership", "Hospital Ownership (uncollapsed; check only)"),
])
chi_tab.to_csv(REP / "chi_square_tests.csv", index=False)
with pd.option_context("display.float_format", "{:.4g}".format):
    print(chi_tab.to_string(index=False))
print()
print("Note: the uncollapsed ownership table has cells with expected count < 5,"
      " which is why the collapsed version is the one reported.")
""")

# ---------------- Step 5
md(r"""
## Step 5. Check the assumptions of logistic regression

Logistic regression has a short list of assumptions. We check each one and write down the result.

1. **Binary outcome.** The outcome must have exactly two values.
2. **Independent observations.** Each row should be a different hospital. We confirm there is one row per Facility ID. (Hospitals in the same health system may share practices; that is a limitation we note, not something this file lets us test.)
3. **No severe multicollinearity.** Predictors should not be near-copies of each other. We compute the **VIF** (variance inflation factor) for each dummy column and the **GVIF** (generalized VIF) for each multi-category predictor. GVIF^(1/(2·df)) is comparable to √VIF; values under about 2.2 (VIF under about 5) are commonly treated as acceptable.
4. **Enough events per variable (EPV).** Rule of thumb: the smaller of (events, non-events) divided by the number of estimated slope parameters should be at least 10.
5. **No complete separation / no empty cells.** If a category were 100% or 0% high-rated, its odds ratio would be infinite and the model would fail. We check every category's cross-tab.
6. **Linearity of the logit.** This applies only to *continuous* predictors. All three of our predictors are categorical, so this assumption does not apply.

**Special issue: VA aliasing.** Hospital type "Acute Care - Veterans Administration" and ownership "Veterans Health Administration" may label the exact same hospitals. If so, the two dummy columns are identical and the model cannot separate them (the design matrix is *rank deficient*). We verify that below and show the fix.
""")
code(r"""
# 1. Binary outcome
print("1) Outcome values:", sorted(rated["high_rating"].unique()), "->",
      "binary" if rated["high_rating"].nunique() == 2 else "NOT binary")

# 2. Independence: one row per hospital
print("2) Rows:", len(rated), "| unique Facility IDs:", rated["Facility ID"].nunique(),
      "| duplicates:", int(rated["Facility ID"].duplicated().sum()))

# VA aliasing check
print()
print("VA aliasing check (rated sample):")
print(pd.crosstab(rated["Hospital Type"].eq("Acute Care - Veterans Administration").rename("VA hospital type"),
                  rated["Hospital Ownership"].eq("Veterans Health Administration").rename("VHA ownership")))
print("Same set of hospitals:", ALIASED)

# Show the rank problem if both dummies were kept
X_alias = pd.get_dummies(rated[["type_grp", "ownership_grp", "Emergency Services"]], dtype=float)
X_alias = X_alias.drop(columns=[f"type_grp_{REF_TYPE}", f"ownership_grp_{REF_OWN}",
                                f"Emergency Services_{REF_ER}"])
X_alias.insert(0, "const", 1.0)
print(f"Design with BOTH VA dummies: {X_alias.shape[1]} columns, rank {np.linalg.matrix_rank(X_alias.values)}"
      " -> rank deficient (one column is redundant)" if np.linalg.matrix_rank(X_alias.values) < X_alias.shape[1]
      else "Design with both VA dummies is full rank")
""")
md(r"""
**How the model handles the aliasing.** Because the two VA labels describe the same 112 hospitals, the VHA ownership dummy is removed by coding those hospitals' ownership to the reference level inside the model (column `ownership_model`). The VA effect is then carried entirely by the hospital-type term. Its odds ratio must be read as **"VA hospitals (VA type and VHA ownership together) versus the reference group"**, not as a pure type effect or a pure ownership effect. The model design matrix is checked for full rank next.
""")
code(r"""
# Model design matrix (after the alias fix)
X = pd.get_dummies(rated[["type_grp", "ownership_model", "Emergency Services"]], dtype=float)
X = X.drop(columns=[f"type_grp_{REF_TYPE}", f"ownership_model_{REF_OWN}", f"Emergency Services_{REF_ER}"])
Xc = X.copy()
Xc.insert(0, "const", 1.0)
print(f"Model design: {Xc.shape[1]} columns (1 intercept + {X.shape[1]} dummies), "
      f"rank {np.linalg.matrix_rank(Xc.values)} -> {'full rank' if np.linalg.matrix_rank(Xc.values)==Xc.shape[1] else 'RANK DEFICIENT'}")

# 3a. VIF for each dummy column (with intercept in the design)
vif = pd.DataFrame({
    "dummy_column": X.columns,
    "VIF": [variance_inflation_factor(Xc.values, i + 1) for i in range(X.shape[1])],
})
print()
print("3a) VIF by dummy column:")
print(vif.round(3).to_string(index=False))

# 3b. GVIF by predictor (Fox & Monette, 1992): det(R11) * det(R22) / det(R)
R = np.corrcoef(X.values, rowvar=False)
groups = {
    "Hospital Type": [c for c in X.columns if c.startswith("type_grp_")],
    "Hospital Ownership": [c for c in X.columns if c.startswith("ownership_model_")],
    "Emergency Services": [c for c in X.columns if c.startswith("Emergency Services_")],
}
cols = list(X.columns)
gvif_rows = []
for name, gcols in groups.items():
    idx = [cols.index(c) for c in gcols]
    rest = [i for i in range(len(cols)) if i not in idx]
    gvif = (np.linalg.det(R[np.ix_(idx, idx)]) * np.linalg.det(R[np.ix_(rest, rest)])
            / np.linalg.det(R))
    df_g = len(idx)
    gvif_rows.append({"predictor": name, "df": df_g, "GVIF": gvif,
                      "GVIF^(1/(2*df))": gvif ** (1 / (2 * df_g))})
gvif_tab = pd.DataFrame(gvif_rows)
print()
print("3b) GVIF by predictor:")
print(gvif_tab.round(3).to_string(index=False))
vif_out = pd.concat([vif.assign(level="dummy"), gvif_tab.assign(level="predictor")], ignore_index=True)
vif_out.to_csv(REP / "vif_gvif.csv", index=False)
print()
print("Max dummy VIF: {:.3f} | max GVIF^(1/(2df)): {:.3f}".format(
    vif["VIF"].max(), gvif_tab["GVIF^(1/(2*df))"].max()))
""")
code(r"""
# 4. Events per variable
n_events = int(rated["high_rating"].sum())
n_nonevents = int((rated["high_rating"] == 0).sum())
n_params = X.shape[1]  # slope parameters (dummies), excluding the intercept
EPV = min(n_events, n_nonevents) / n_params
print(f"4) Events (high) = {n_events}, non-events = {n_nonevents}, slope parameters = {n_params}")
print(f"   EPV = min({n_events}, {n_nonevents}) / {n_params} = {EPV:.1f}  ->",
      "meets >= 10" if EPV >= 10 else "BELOW 10")

# 5. Separation / sparse cells: every model level must contain both outcomes
print()
print("5) Cross-tabs of each model level by outcome:")
sep_rows = []
for col in ["type_grp", "ownership_model", "Emergency Services"]:
    ct = pd.crosstab(rated[col], rated["high_rating"])
    for lvl, r in ct.iterrows():
        sep_rows.append({"predictor": col, "level": lvl, "n_not_high": int(r.get(0, 0)),
                         "n_high": int(r.get(1, 0))})
sep = pd.DataFrame(sep_rows)
sep["min_cell"] = sep[["n_not_high", "n_high"]].min(axis=1)
print(sep.to_string(index=False))
print("Smallest cell count:", int(sep["min_cell"].min()), "| any zero cells:", bool((sep["min_cell"] == 0).any()))

# Joint cells: type x emergency services (the smallest structural combination)
print()
print("Type x Emergency Services x outcome:")
print(pd.crosstab([rated["type_grp"], rated["Emergency Services"]], rated["high_rating"]))

print("Note: the 3 VA hospitals without an ER are all high-rated (a zero cell in this joint table).")
print("The model has main effects only (no type x ER interaction term), so no coefficient is")
print("estimated from that cell alone and there is no separation; the converged fit and finite")
print("standard errors in Step 6 confirm this.")
print()
print("6) Linearity of the logit: not applicable (all predictors are categorical).")
""")

# ---------------- Step 6
md(r"""
## Step 6. Fit the logistic regression and run the likelihood-ratio test

**What:** fit the model `high_rating ~ Hospital Type + Hospital Ownership + Emergency Services` with statsmodels, plus an intercept-only ("null") model that predicts the same probability for every hospital.
**Why the LR test:** it compares how well the two models fit the data. The statistic is

LR = 2 × (log-likelihood of full model − log-likelihood of null model),

which follows a chi-square distribution with degrees of freedom equal to the number of slope coefficients when H0 is true. If p < 0.05, we reject H0 and conclude that at least one structural characteristic is associated with the odds of a high rating.

**Odds ratios.** Each coefficient is on the log-odds scale; exponentiating it gives an odds ratio (OR). OR > 1 means higher odds of a 4–5 star rating than the reference group, holding the other predictors constant; OR < 1 means lower odds. 95% confidence intervals are Wald intervals.
""")
code(r"""
model_df = rated.rename(columns={"Emergency Services": "er"})
formula = (f'high_rating ~ C(type_grp, Treatment("{REF_TYPE}"))'
           f' + C(ownership_model, Treatment("{REF_OWN}"))'
           f' + C(er, Treatment("{REF_ER}"))')
m_full = smf.logit(formula, data=model_df).fit(disp=False, maxiter=200)
m_null = smf.logit("high_rating ~ 1", data=model_df).fit(disp=False)
print(m_full.summary())
print("Converged:", m_full.mle_retvals["converged"])
""")
code(r"""
lr_stat = 2 * (m_full.llf - m_null.llf)
lr_df = int(m_full.df_model)
lr_p = stats.chi2.sf(lr_stat, lr_df)
print("Likelihood-ratio test (full vs intercept-only)")
print(f"  log-likelihood full = {m_full.llf:.4f}, null = {m_null.llf:.4f}")
print(f"  LR = 2*(llf - llnull) = {lr_stat:.4f}, df = {lr_df}, p = {lr_p:.4g}")
print(f"  statsmodels check:   LR = {m_full.llr:.4f}, p = {m_full.llr_pvalue:.4g}",
      "-> MATCH" if np.isclose(lr_stat, m_full.llr) and np.isclose(lr_p, m_full.llr_pvalue) else "-> MISMATCH")
DECISION = "Reject H0" if lr_p < ALPHA else "Fail to reject H0"
print(f"  alpha = {ALPHA} -> {DECISION}")
""")
code(r"""
def pretty(term):
    if term == "Intercept":
        return "Intercept (reference odds)"
    label = term.split("[T.")[1].rstrip("]")
    if term.startswith("C(type_grp"):
        return f"Type: {label}"
    if term.startswith("C(ownership_model"):
        return f"Ownership: {label}"
    if term.startswith("C(er"):
        return "Emergency services: No" if label == "No" else f"Emergency services: {label}"
    return term

ci = m_full.conf_int()
or_table = pd.DataFrame({
    "term": [pretty(t) for t in m_full.params.index],
    "coef": m_full.params.values,
    "std_err": m_full.bse.values,
    "z": m_full.tvalues.values,
    "p_value": m_full.pvalues.values,
    "odds_ratio": np.exp(m_full.params.values),
    "ci_low": np.exp(ci[0].values),
    "ci_high": np.exp(ci[1].values),
}, index=m_full.params.index)
n_by_term = {}
for t in m_full.params.index:
    if t.startswith("C(type_grp"):
        n_by_term[t] = int((rated["type_grp"] == t.split("[T.")[1].rstrip("]")).sum())
    elif t.startswith("C(ownership_model"):
        n_by_term[t] = int((rated["ownership_model"] == t.split("[T.")[1].rstrip("]")).sum())
    elif t.startswith("C(er"):
        n_by_term[t] = int((rated["Emergency Services"] == t.split("[T.")[1].rstrip("]")).sum())
or_table["n_in_group"] = pd.Series(n_by_term).astype("Int64")
or_table.to_csv(REP / "odds_ratios.csv", index=False)
with pd.option_context("display.float_format", "{:.4g}".format):
    print(or_table.drop(columns=["coef", "std_err"]).to_string(index=False))
""")

# ---------------- Step 7
md(r"""
## Step 7. Practical significance

**What:** decide whether each effect is big enough to matter in practice, not just statistically detectable.
**Why:** with 3,166 hospitals, even small differences can produce small p-values. Rubric section C5 asks for practical significance separately.

**Pre-stated thresholds (set in Step 0):** an odds ratio **≥ 1.5 or ≤ 0.67** is treated as practically meaningful. (0.67 ≈ 1/1.5, so the band is symmetric on the odds scale.)

We also translate each effect into **percentage points** of probability, which is easier for managers to read: for each category, we predict every hospital's probability as if it were in that category and as if it were in the reference category (keeping its other characteristics as they are), then average the difference. This is the **average marginal effect (AME)** of a discrete change, and it is checked against statsmodels' `get_margeff`.

Two flags are reported: *point estimate meaningful* (OR beyond the threshold and p < 0.05), and a stricter *whole CI beyond threshold*.
""")
code(r"""
def ame_for(var, level, ref):
    a = model_df.copy(); a[var] = level
    b = model_df.copy(); b[var] = ref
    return float((m_full.predict(a) - m_full.predict(b)).mean())

ame = {}
for t in m_full.params.index:
    if t == "Intercept":
        continue
    lvl = t.split("[T.")[1].rstrip("]")
    if t.startswith("C(type_grp"):
        ame[t] = ame_for("type_grp", lvl, REF_TYPE)
    elif t.startswith("C(ownership_model"):
        ame[t] = ame_for("ownership_model", lvl, REF_OWN)
    elif t.startswith("C(er"):
        ame[t] = ame_for("er", lvl, REF_ER)

# Cross-check with statsmodels (discrete change for dummy regressors).
# For a single yes/no variable (Emergency Services) the two methods must agree exactly.
# For multi-level factors they differ slightly, because statsmodels flips one dummy column at a
# time (which can momentarily give a hospital two ownership categories); the manual
# "everyone in category X vs everyone in the reference" version is the one we report.
mfx = m_full.get_margeff(at="overall", dummy=True).summary_frame()
check = pd.DataFrame({"manual": pd.Series(ame), "statsmodels": mfx["dy/dx"]})
er_term = [t for t in check.index if t.startswith("C(er")][0]
print("AME check for Emergency Services (binary): manual = {:.6f}, statsmodels = {:.6f}".format(
    check.loc[er_term, "manual"], check.loc[er_term, "statsmodels"]))
print("Max |difference| across multi-level factor terms: {:.4f} (expected, see comment)".format(
    float((check["manual"] - check["statsmodels"]).drop(er_term).abs().max())))

ps = or_table.drop(index="Intercept").copy()
ps["AME_pct_points"] = pd.Series(ame) * 100
ps["stat_sig"] = ps["p_value"] < ALPHA
ps["OR_beyond_threshold"] = (ps["odds_ratio"] >= OR_HIGH) | (ps["odds_ratio"] <= OR_LOW)
ps["stat_and_practical"] = ps["stat_sig"] & ps["OR_beyond_threshold"]
ps["CI_entirely_beyond_threshold"] = (ps["ci_low"] >= OR_HIGH) | (ps["ci_high"] <= OR_LOW)
ps_out = ps[["term", "n_in_group", "odds_ratio", "ci_low", "ci_high", "p_value", "AME_pct_points",
             "stat_sig", "OR_beyond_threshold", "stat_and_practical", "CI_entirely_beyond_threshold"]]
ps_out.to_csv(REP / "practical_significance.csv", index=False)
with pd.option_context("display.float_format", "{:.3g}".format):
    print(ps_out.to_string(index=False))

# Predicted probability for the reference profile
ref_row = pd.DataFrame({"type_grp": [REF_TYPE], "ownership_model": [REF_OWN], "er": [REF_ER]})
P_REF = float(m_full.predict(ref_row).iloc[0])
print(f"\nPredicted probability of a high rating for the reference profile "
      f"(non-profit private acute care hospital with ER): {P_REF:.3f}")
""")

# ---------------- Step 8
md(r"""
## Step 8. Supplementary model diagnostics (NOT the hypothesis test)

**What:** describe how well the model fits and predicts.
**Why:** the LR test answers *"is there an association?"* These diagnostics answer *"how much of the story does structure explain?"* They are context only; they do not change the hypothesis-test decision.

- **McFadden pseudo-R²** = 1 − llf/llnull. Values for logistic models are naturally lower than linear-regression R²; values of roughly 0.2–0.4 are often described as a good fit. A low value means hospital structure explains only a small share of the variation in ratings, and most of what drives a high rating lies outside these three variables.
- **Accuracy vs. a majority baseline.** The baseline always predicts the most common class ("not high"). If the model barely beats it, structure alone is a weak tool for *predicting* an individual hospital's rating.
- **ROC AUC.** 0.5 = no better than chance, 1.0 = perfect ranking.
- **Hosmer–Lemeshow and a calibration table.** Do predicted probabilities match observed rates?

Two versions are shown: in-sample (model fit on all 3,166 hospitals) and a stratified 80/20 hold-out split (seed 42) that reproduces the first notebook's numbers.
""")
code(r"""
y = model_df["high_rating"].values
p_hat = m_full.predict(model_df).values
y_pred = (p_hat >= 0.5).astype(int)
majority = int(np.round(y.mean()))  # 0 if fewer than half are high
baseline_acc = float((y == majority).mean())

PSEUDO_R2 = float(m_full.prsquared)
ACC_IN = accuracy_score(y, y_pred)
AUC_IN = roc_auc_score(y, p_hat)
cm = confusion_matrix(y, y_pred, labels=[0, 1])
print(f"McFadden pseudo-R2 = {PSEUDO_R2:.4f} (manual: {1 - m_full.llf / m_null.llf:.4f})")
print(f"In-sample accuracy at 0.5 = {ACC_IN:.4f} | majority baseline (always predict {majority}) = {baseline_acc:.4f}")
print(f"In-sample ROC AUC = {AUC_IN:.4f}")
print("Confusion matrix (rows = actual 0/1, cols = predicted 0/1):")
cm_df = pd.DataFrame(cm, index=["actual_not_high", "actual_high"], columns=["pred_not_high", "pred_high"])
print(cm_df.to_string())
cm_df.to_csv(REP / "confusion_matrix_in_sample.csv")

# Hold-out split (same formula refit on 80%, evaluated on 20%)
train, test = train_test_split(model_df, test_size=0.20, random_state=RANDOM_STATE,
                               stratify=model_df["high_rating"])
m_train = smf.logit(formula, data=train).fit(disp=False, maxiter=200)
p_test = m_train.predict(test).values
y_test = test["high_rating"].values
ACC_TEST = accuracy_score(y_test, (p_test >= 0.5).astype(int))
BASE_TEST = float((y_test == 0).mean())
AUC_TEST = roc_auc_score(y_test, p_test)
print()
print(f"Hold-out (n_train={len(train)}, n_test={len(test)}): accuracy = {ACC_TEST:.4f}, "
      f"baseline = {BASE_TEST:.4f}, AUC = {AUC_TEST:.4f}")
print("Hold-out confusion matrix:")
print(pd.DataFrame(confusion_matrix(y_test, (p_test >= 0.5).astype(int), labels=[0, 1]),
                   index=["actual_not_high", "actual_high"], columns=["pred_not_high", "pred_high"]).to_string())

diag = pd.DataFrame([
    {"metric": "McFadden pseudo-R2", "value": PSEUDO_R2},
    {"metric": "Accuracy at 0.5 (in-sample)", "value": ACC_IN},
    {"metric": "Majority baseline accuracy (in-sample)", "value": baseline_acc},
    {"metric": "ROC AUC (in-sample)", "value": AUC_IN},
    {"metric": "Accuracy at 0.5 (20% hold-out)", "value": ACC_TEST},
    {"metric": "Majority baseline accuracy (20% hold-out)", "value": BASE_TEST},
    {"metric": "ROC AUC (20% hold-out)", "value": AUC_TEST},
])
""")
code(r"""
# Distinct predicted probabilities: with only categorical predictors there are few covariate patterns
print("Distinct covariate patterns / predicted probabilities:", len(np.unique(np.round(p_hat, 10))))

# Hosmer-Lemeshow: group by deciles of predicted probability (ties make some groups merge)
hl = pd.DataFrame({"y": y, "p": p_hat})
hl["group"] = pd.qcut(hl["p"].rank(method="dense"), q=10, labels=False, duplicates="drop")
cal = hl.groupby("group").agg(n=("y", "size"), observed_high=("y", "sum"), expected_high=("p", "sum"),
                              mean_pred=("p", "mean"), obs_rate=("y", "mean"))
g = len(cal)
hl_stat = float((((cal["observed_high"] - cal["expected_high"]) ** 2)
                 / (cal["expected_high"] * (1 - cal["expected_high"] / cal["n"]))).sum())
hl_df = g - 2
hl_p = float(stats.chi2.sf(hl_stat, hl_df))
print(f"Hosmer-Lemeshow: groups = {g}, statistic = {hl_stat:.3f}, df = {hl_df}, p = {hl_p:.4f}")
print("(p > 0.05 means no evidence of poor calibration; ties among predicted values make the groups uneven.)")
print()
print("Calibration table:")
print(cal.round(3).to_string())
cal.to_csv(REP / "calibration_table.csv")
diag = pd.concat([diag, pd.DataFrame([
    {"metric": "Hosmer-Lemeshow statistic", "value": hl_stat},
    {"metric": "Hosmer-Lemeshow df", "value": hl_df},
    {"metric": "Hosmer-Lemeshow p", "value": hl_p}])], ignore_index=True)
diag.to_csv(REP / "model_diagnostics.csv", index=False)
""")

# ---------------- Step 9
md(r"""
## Step 9. Sensitivity checks

**What:** (a) refit the model **without VA hospitals**, and (b) look at who was excluded because they have no rating.
**Why (a):** the VA effect is the largest in the model and it is the aliased category. If the LR test only rejects H0 because of the VA hospitals, the conclusion would be fragile. Removing them answers: *do type, ownership, and emergency services still matter among non-VA hospitals?*
**Why (b):** the model describes only rated hospitals. If some kinds of hospitals are much less likely to be rated, the sample is not representative of all hospitals (**selection bias**). That limits how far the results generalize.
""")
code(r"""
nva = model_df[model_df["Hospital Type"] != "Acute Care - Veterans Administration"].copy()
nva_own_counts = nva["ownership_model"].value_counts()
print("Non-VA sample:", len(nva), "| high-rated share: {:.4f}".format(nva["high_rating"].mean()))
print("Ownership levels in the non-VA sample (collapse rule still satisfied):")
print(nva_own_counts.to_string())
f_nva = (f'high_rating ~ C(type_grp, Treatment("{REF_TYPE}"))'
         f' + C(ownership_model, Treatment("{REF_OWN}"))'
         f' + C(er, Treatment("{REF_ER}"))')
m_nva = smf.logit(f_nva, data=nva).fit(disp=False, maxiter=200)
m_nva0 = smf.logit("high_rating ~ 1", data=nva).fit(disp=False)
lr_nva = 2 * (m_nva.llf - m_nva0.llf)
df_nva = int(m_nva.df_model)
p_nva = stats.chi2.sf(lr_nva, df_nva)
print(f"\nLR test without VA hospitals: LR = {lr_nva:.4f}, df = {df_nva}, p = {p_nva:.4g}, "
      f"pseudo-R2 = {m_nva.prsquared:.4f} -> {'Reject H0' if p_nva < ALPHA else 'Fail to reject H0'}")
ci_nva = m_nva.conf_int()
or_nva = pd.DataFrame({"term": [pretty(t) for t in m_nva.params.index],
                       "odds_ratio": np.exp(m_nva.params.values),
                       "ci_low": np.exp(ci_nva[0].values), "ci_high": np.exp(ci_nva[1].values),
                       "p_value": m_nva.pvalues.values})
with pd.option_context("display.float_format", "{:.4g}".format):
    print(or_nva.to_string(index=False))
or_nva.to_csv(REP / "sensitivity_no_VA_odds_ratios.csv", index=False)
""")
code(r"""
df_all = df.copy()
df_all["rated"] = df_all["rating"].isin([1, 2, 3, 4, 5])
def unrated_share(col):
    t = df_all.groupby(col)["rated"].agg(n="size", n_rated="sum")
    t["n_unrated"] = t["n"] - t["n_rated"]
    t["pct_unrated"] = (t["n_unrated"] / t["n"] * 100).round(1)
    return t.sort_values("n", ascending=False)

sel_type = unrated_share("Hospital Type")
sel_er = unrated_share("Emergency Services")
sel_own = unrated_share("Hospital Ownership")
print("Unrated share by hospital type (all 5,435 hospitals):")
print(sel_type.to_string()); print()
print("Unrated share by emergency services:")
print(sel_er.to_string()); print()
print("Unrated share by ownership:")
print(sel_own.to_string())
pd.concat({"Hospital Type": sel_type, "Emergency Services": sel_er, "Hospital Ownership": sel_own}
          ).to_csv(REP / "unrated_share_selection.csv")

# Among types that CAN be rated (acute, CAH, VA): unrated share by ER status
eligible = df_all[df_all["Hospital Type"].isin([REF_TYPE, "Critical Access Hospitals",
                                                "Acute Care - Veterans Administration"])]
print("\nAmong acute care, critical access, and VA hospitals only: unrated share by ER status")
print(eligible.groupby("Emergency Services")["rated"].agg(n="size", pct_unrated=lambda s: round((1 - s.mean()) * 100, 1)).to_string())

sens = pd.DataFrame([
    {"check": "Main model (all rated)", "n": len(model_df), "LR": lr_stat, "df": lr_df, "p": lr_p,
     "pseudo_R2": PSEUDO_R2},
    {"check": "Excluding VA hospitals", "n": len(nva), "LR": lr_nva, "df": df_nva, "p": p_nva,
     "pseudo_R2": m_nva.prsquared},
])
sens.to_csv(REP / "sensitivity_summary.csv", index=False)
""")

# ---------------- Step 10
md(r"""
## Step 10. Final figures

**What:** three publication-ready charts saved to `figures/` at 200 dpi.

- **Figure A:** high-rating rate by ownership, with the number of hospitals in each group and a dashed line at the overall rate. This is the descriptive picture.
- **Figure B:** forest plot of the odds ratios from the model with 95% confidence intervals on a log scale. The vertical line at 1 means "no difference from the reference group". The shaded band (0.67 to 1.5) is the zone we pre-defined as **not practically meaningful**; points outside it with CIs that do not cross 1 are effects that are both statistically and practically significant.
- **Figure C:** ROC curve (supplementary), showing how well predicted probabilities rank high-rated hospitals above others.
""")
code(r"""
# Figure A: high-rating rate by ownership (collapsed groups, VHA shown separately)
t = desc["ownership"].sort_values("pct_high")
fig, ax = plt.subplots(figsize=(9.5, 5.5))
colors = ["#C44E52" if v < overall_rate * 100 else "#4C72B0" for v in t["pct_high"]]
bars = ax.barh(t.index, t["pct_high"], color=colors)
ax.axvline(overall_rate * 100, color="black", linestyle="--", linewidth=1, zorder=1)
ax.text(overall_rate * 100 + 0.8, -0.9, f"Overall rate {overall_rate*100:.1f}%", fontsize=9)
for b, (_, r) in zip(bars, t.iterrows()):
    ax.text(r["pct_high"] + 0.8, b.get_y() + b.get_height() / 2,
            f"{r['pct_high']:.1f}%  (n = {int(r['n']):,})", va="center", fontsize=9, zorder=3,
            bbox=dict(facecolor="white", edgecolor="none", pad=1))
ax.set_xlim(0, 100)
ax.set_ylim(-1.3, len(t) - 0.4)
ax.set_xlabel("Percent of rated hospitals with a 4- or 5-star overall rating")
ax.set_title(f"High CMS star rating by hospital ownership (rated hospitals, n = {len(rated):,})")
ax.spines[["top", "right"]].set_visible(False)
fig.text(0.01, -0.02, "Source: CMS Hospital General Information (xubh-q36u), downloaded Nov 16, 2026. "
         "'Other ownership' = Physician, Government - Federal, Tribal (each < 30 rated).", fontsize=7.5)
fig.tight_layout()
FIG_A = FIG / "fig_a_high_rating_rate_by_ownership.png"
fig.savefig(FIG_A, dpi=FIG_DPI, bbox_inches="tight")
plt.show()
print("Saved", FIG_A.relative_to(ROOT))
""")
code(r"""
# Figure B: forest plot of odds ratios
fp = or_table.drop(index="Intercept").sort_values("odds_ratio")
fig, ax = plt.subplots(figsize=(9.5, 5.8))
ax.axvspan(OR_LOW, OR_HIGH, color="0.88", zorder=0,
           label=f"Not practically meaningful ({OR_LOW}–{OR_HIGH})")
ax.axvline(1, color="black", linewidth=1, zorder=1)
ypos = np.arange(len(fp))
sig = fp["p_value"] < ALPHA
ax.errorbar(fp["odds_ratio"], ypos,
            xerr=[fp["odds_ratio"] - fp["ci_low"], fp["ci_high"] - fp["odds_ratio"]],
            fmt="none", ecolor="0.3", capsize=3, zorder=2)
ax.scatter(fp["odds_ratio"][sig], ypos[sig.values], color="#4C72B0", s=45, zorder=3, label="p < 0.05")
ax.scatter(fp["odds_ratio"][~sig], ypos[~sig.values], facecolor="white", edgecolor="#4C72B0", s=45,
           zorder=3, label="p ≥ 0.05")
for yy, (_, r) in zip(ypos, fp.iterrows()):
    ax.text(11.5, yy, f"{r['odds_ratio']:.2f} ({r['ci_low']:.2f}–{r['ci_high']:.2f})", va="center", fontsize=8.5)
ax.set_yticks(ypos)
ax.set_yticklabels([f"{lbl}  (n={n:,})" for lbl, n in zip(fp["term"], fp["n_in_group"])])
ax.set_xscale("log")
ax.set_xlim(0.2, 30)
ax.set_xticks([0.25, 0.5, 1, 1.5, 2, 4, 8])
ax.set_xticklabels(["0.25", "0.5", "1", "1.5", "2", "4", "8"])
ax.minorticks_off()
ax.set_xlabel("Odds ratio for a 4–5 star rating (log scale), 95% CI")
ax.set_title("Adjusted odds ratios vs. non-profit private acute care hospital with ER")
ax.legend(loc="lower right", fontsize=8, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.text(0.01, -0.02, f"Logistic regression, n = {len(model_df):,} rated hospitals. LR = {lr_stat:.2f}, "
         f"df = {lr_df}, p = {lr_p:.2g}. VA type includes VHA ownership (same hospitals).", fontsize=7.5)
fig.tight_layout()
FIG_B = FIG / "fig_b_odds_ratio_forest_plot.png"
fig.savefig(FIG_B, dpi=FIG_DPI, bbox_inches="tight")
plt.show()
print("Saved", FIG_B.relative_to(ROOT))
""")
code(r"""
# Figure C: ROC curves (supplementary)
fig, ax = plt.subplots(figsize=(5.8, 5.4))
fpr, tpr, _ = roc_curve(y, p_hat)
ax.plot(fpr, tpr, color="#4C72B0", label=f"In-sample (AUC = {AUC_IN:.3f})")
fpr2, tpr2, _ = roc_curve(y_test, p_test)
ax.plot(fpr2, tpr2, color="#DD8452", linestyle="--", label=f"20% hold-out (AUC = {AUC_TEST:.3f})")
ax.plot([0, 1], [0, 1], color="0.6", linewidth=1, label="Chance (AUC = 0.5)")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("ROC curve: structure-only model (supplementary)")
ax.legend(loc="lower right", fontsize=8.5, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
FIG_C = FIG / "fig_c_roc_curve.png"
fig.savefig(FIG_C, dpi=FIG_DPI, bbox_inches="tight")
plt.show()
print("Saved", FIG_C.relative_to(ROOT))
""")

# ---------------- Step 11
md(r"""
## Step 11. Results summary for Task 2 / Task 3

**What:** print every key number from the variables computed above, so the write-up never relies on numbers typed by hand. The same text is saved to `reports/results_summary.md`.
**Why:** if the data or a rule ever changes, re-running the notebook regenerates this summary automatically.
""")
code(r"""
def fmt_or(term_key, table=or_table):
    r = table.loc[term_key]
    return f"OR {r['odds_ratio']:.2f} (95% CI {r['ci_low']:.2f}–{r['ci_high']:.2f}), p = {r['p_value']:.3g}"

lines = []
lines.append("# Results summary (generated by notebooks/02_full_analysis.ipynb)\n")
lines.append(f"- Data: CMS Hospital General Information (xubh-q36u), SHA-256 {file_hash[:12]}…, "
             f"{df_raw.shape[0]:,} hospitals x {df_raw.shape[1]} columns.")
lines.append(f"- Excluded (no published rating): {df_raw.shape[0] - len(rated):,}. Modeling sample: n = {len(rated):,}; "
             f"high-rated (4–5 stars) = {n_events:,} ({overall_rate*100:.2f}%). No imputation.")
lines.append(f"- Collapsed to 'Other ownership' (< {SPARSE_THRESHOLD} rated): {collapse_note}.")
lines.append(f"- VA type and VHA ownership are the same {int(vha_own.sum())} hospitals: {ALIASED}; "
             "VHA ownership dummy removed, VA effect carried by the type term.")
lines.append("")
lines.append("## Hypothesis test (alpha = 0.05)")
lines.append(f"- LR = {lr_stat:.2f}, df = {lr_df}, p = {lr_p:.3g} -> {DECISION}.")
lines.append(f"- McFadden pseudo-R² = {PSEUDO_R2:.3f}.")
lines.append("")
lines.append("## Odds ratios (reference: non-profit private acute care hospital with ER)")
for t in or_table.index:
    if t == "Intercept":
        continue
    flag = " **[statistically and practically significant]**" if ps.loc[t, "stat_and_practical"] else ""
    lines.append(f"- {or_table.loc[t, 'term']} (n = {or_table.loc[t, 'n_in_group']:,}): {fmt_or(t)}; "
                 f"AME = {ps.loc[t, 'AME_pct_points']:+.1f} percentage points{flag}")
lines.append(f"- Reference-profile predicted probability of a high rating: {P_REF:.3f}.")
lines.append("")
lines.append("## Chi-square tests of independence")
for _, r in chi_tab.iterrows():
    lines.append(f"- {r['predictor']}: chi2 = {r['chi2']:.2f}, df = {int(r['df'])}, p = {r['p_value']:.3g}, "
                 f"Cramér's V = {r['cramers_v']:.3f}")
lines.append("")
lines.append("## Assumptions")
lines.append(f"- Max dummy VIF = {vif['VIF'].max():.2f}; GVIF^(1/(2df)): " +
             ", ".join(f"{r['predictor']} {r['GVIF^(1/(2*df))']:.3f}" for _, r in gvif_tab.iterrows()) + ".")
lines.append(f"- EPV = {EPV:.1f} (min({n_events}, {n_nonevents}) / {n_params}). "
             f"Smallest outcome cell = {int(sep['min_cell'].min())}; zero cells: {bool((sep['min_cell']==0).any())}.")
lines.append("")
lines.append("## Supplementary diagnostics (context only)")
lines.append(f"- In-sample accuracy {ACC_IN:.3f} vs majority baseline {baseline_acc:.3f}; ROC AUC {AUC_IN:.3f}.")
lines.append(f"- 20% hold-out accuracy {ACC_TEST:.3f} vs baseline {BASE_TEST:.3f}; AUC {AUC_TEST:.3f}.")
lines.append(f"- Hosmer–Lemeshow = {hl_stat:.2f}, df = {hl_df}, p = {hl_p:.3f}.")
lines.append("")
lines.append("## Sensitivity")
lines.append(f"- Excluding VA hospitals (n = {len(nva):,}): LR = {lr_nva:.2f}, df = {df_nva}, p = {p_nva:.3g} -> "
             f"{'Reject H0' if p_nva < ALPHA else 'Fail to reject H0'}.")
lines.append(f"- Unrated share: critical access {sel_type.loc['Critical Access Hospitals','pct_unrated']}%, "
             f"acute care {sel_type.loc[REF_TYPE,'pct_unrated']}%, VA {sel_type.loc['Acute Care - Veterans Administration','pct_unrated']}%; "
             f"no ER {sel_er.loc['No','pct_unrated']}% vs ER {sel_er.loc['Yes','pct_unrated']}%.")
summary = "\n".join(lines)
(REP / "results_summary.md").write_text(summary + "\n")
print(summary)
""")
md(r"""
### Interpretation notes (read before writing)

- **Verified results vs. interpretation.** Every number above comes from the executed code. Statements about *why* a group differs (for example, why VA hospitals rate higher) are interpretation and should be labeled as such in Task 3.
- **Association, not causation.** This is a cross-sectional, observational dataset. Structure is not randomly assigned, and size, case mix, region, and teaching status are not in the model.
- **Small explanatory share.** The LR test shows structure is associated with the odds of a high rating, but the low pseudo-R² and modest accuracy gain show that structure alone explains only a small part of the variation. That is a finding to report, not a flaw to hide.
- **Generalization.** Results apply to *rated* hospitals only. Critical access hospitals and hospitals without emergency services are mostly unrated, so their estimates describe a selected subset.
""")

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parent.parent / "notebooks" / "02_full_analysis.ipynb"
nbf.write(nb, out)
print("Wrote", out)
