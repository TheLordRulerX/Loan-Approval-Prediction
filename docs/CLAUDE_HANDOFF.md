# Claude Handoff: Migrate the Loan Approval Project to Kaggle S4E10

## Objective

Refactor this repository into a polished, working loan approval prediction application built around the Kaggle Playground Series S4E10 dataset. Replace the old dataset/model pipeline throughout the project. Build a coherent preprocessing and training pipeline, compare exactly three classifiers, expose an interactive prediction app with a probability, and show a Matplotlib approval-rate visualization grouped by credit history. Write all public-facing copy as a professional portfolio project. Do not mention a course, class, assignment, instructor, grading, or student submission anywhere in product copy or README.

Do not claim the synthetic records are real applicants or that the predictions are professional lending advice. Make a concise, accurate note that the dataset is synthetic and the demo is educational/research-oriented.

## Current Repository Layout

```text
Loan-Approval-Prediction/
├── .gitignore
├── README.md
├── requirements.txt
├── app.py                         # legacy app; replace/refactor
├── api/                           # reserved for optional API layer
├── data/
│   ├── raw/
│   │   ├── train.csv              # Kaggle labeled training data
│   │   ├── test.csv               # Kaggle competition test data, no labels
│   │   └── sample_submission.csv
│   └── processed/
├── docs/
│   └── CLAUDE_HANDOFF.md          # this specification
├── frontend/                      # reserved; Streamlit may stay in app.py
├── models/
│   └── legacy/                    # old model artifacts, never load in new app
├── notebooks/
│   └── archive/                   # legacy notebook, do not use as current pipeline
├── reports/
│   └── figures/
├── src/
└── tests/
```

The old `legacy_loan_prediction_train.csv`, notebook and `.pkl` files are preserved for history. Do not mix them into the new pipeline. Either leave them explicitly archived or remove them only after confirming the new pipeline no longer references them. Never load a legacy pickle in the new app.

## Dataset

Source: Kaggle Playground Series S4E10, competition page:
https://www.kaggle.com/competitions/playground-series-s4e10/data

This is the 2024 competition dataset, generated synthetically from an older loan approval dataset. Attribute Kaggle in the README and explain its synthetic origin accurately. The local raw files are small enough to keep in the repository: `train.csv`, `test.csv`, and `sample_submission.csv`.

`data/raw/train.csv` columns:

```text
id, person_age, person_income, person_home_ownership, person_emp_length,
loan_intent, loan_grade, loan_amnt, loan_int_rate, loan_percent_income,
cb_person_default_on_file, cb_person_cred_hist_length, loan_status
```

Target is `loan_status` (0/1). `id` is a row identifier and must not be used as a predictive feature. `test.csv` has the same feature columns but no target. Do not use test data to fit preprocessing, choose features, select models, or calculate evaluation metrics. The sample submission is only for competition-format reference; a demo prediction app does not need to produce a submission file.

The requested chart by credit history should use `cb_person_cred_hist_length`, a numeric credit-history duration. Create understandable fixed bands (for example 0–4, 5–9, 10–14, 15–19, and 20+ years, verifying that boundaries sensibly cover observed records) and plot empirical approval rate per band from labeled training data. Label it clearly as a dataset-level descriptive chart, not a model output. Optionally include `cb_person_default_on_file` in the EDA, but do not call it the required credit-history chart.

## Required Architecture and File Responsibilities

Implement a small, readable Python package. Keep code modular and avoid putting the entire project in a notebook.

- `src/loan_approval/config.py`: paths, target name, feature names, deterministic seeds, and model/artifact settings.
- `src/loan_approval/data.py`: read the labeled CSV; validate expected columns and target; define the train/validation split; build the preprocessing transformer.
- `src/loan_approval/train.py`: train and compare the three requested models; save the selected fitted full pipeline and metadata.
- `src/loan_approval/predict.py`: load the new artifact and provide a single prediction plus approval probability using the same fitted pipeline.
- `src/loan_approval/visualizations.py`: generate the credit-history approval-rate chart with Matplotlib (return a figure usable by Streamlit and optionally save under `reports/figures/`).
- `app.py`: polished Streamlit interface only; call package functions rather than duplicating preprocessing.
- `tests/`: lightweight unit tests for schema validation, pipeline input handling, probability output, and chart grouping. Tests must not require internet access.
- `requirements.txt`: minimal, accurate runtime/development dependencies. Use `scikit-learn` as the package name, not `sklearn`; include Streamlit, pandas, numpy, matplotlib, and joblib as needed. Add seaborn only if used.
- `README.md`: entirely replace old content with clear professional project documentation and setup instructions.

If adding `pyproject.toml`, ensure imports work from the repository root and document the supported Python version. Prefer a single canonical way to train/run the app.

## Preprocessing Requirements

Build preprocessing with scikit-learn `Pipeline` and `ColumnTransformer` so transformations are fit on training data only and automatically reused at prediction time.

- Exclude `id` and `loan_status` from features.
- Numeric features: `person_age`, `person_income`, `person_emp_length`, `loan_amnt`, `loan_int_rate`, `loan_percent_income`, `cb_person_cred_hist_length`.
- Categorical features: `person_home_ownership`, `loan_intent`, `loan_grade`, `cb_person_default_on_file`.
- Impute numeric missing values with a documented strategy (median is suitable). Impute categorical values with most frequent or a dedicated missing category.
- One-hot encode categorical fields with unknown-category handling (`handle_unknown="ignore"`). Scale numeric fields only if selected models need it; place scaling inside the numeric pipeline. A tree model can harmlessly use the same scaled matrix, but explain choices plainly.
- Do not manually encode categories separately in `app.py`.
- Validate user inputs and preserve exact expected feature names/order via a DataFrame.
- Handle any unexpected input NaNs through the fitted pipeline, but reject impossible negative values for fields that must be nonnegative (income, loan amount, employment years, term/history duration as applicable). Avoid silently clipping user-entered values.

## Model Comparison and Evaluation

Compare exactly three suitably distinct classifiers, for example:

1. Logistic Regression (with scaling in preprocessing)
2. Random Forest Classifier
3. HistGradientBoostingClassifier or GradientBoostingClassifier (choose based on simplicity and reliable probability support)

Use a stratified train/validation split with a fixed seed. If feasible, use repeated stratified cross-validation or multiple fixed-seed splits to report mean ± standard deviation, matching the project’s earlier requested evaluation expectations. Keep the workflow fast on the roughly 59k-row dataset. If using repeated runs, ensure each preprocessing pipeline is fit independently inside each fold to avoid leakage.

Report at least accuracy, precision, recall, F1, and ROC-AUC. Use `zero_division=0`; show a classification report/confusion matrix for the selected model if useful. State which class is positive (`loan_status=1`, approved). Choose a model based on a clearly stated metric and rationale; do not choose solely by accuracy if class imbalance makes that misleading. Save a tidy comparison table and optionally a Matplotlib comparison chart in `reports/`.

The competition `test.csv` has no labels. Do not report its metrics. Do not train or evaluate on `sample_submission.csv`.

The selected final artifact must be a single fitted sklearn pipeline that bundles preprocessing and classifier. Save it under `models/` using joblib, plus a small JSON metadata file with feature schema, selected model, validation metrics, and training timestamp/version if useful. Add model artifacts to `.gitignore` unless there is a deliberate small artifact you want to publish. The app must show a helpful first-run message if the artifact has not been trained yet, with the exact training command.

## Streamlit App Requirements

Create a professional, accessible interface with clear sections and sensible help text.

1. Applicant input form for every model feature except `id`:
   - Age, annual income, home ownership, employment length
   - Loan intent, loan grade, requested amount, interest rate, loan-to-income percentage
   - Prior default flag and credit-history length
2. Validate numeric ranges and units. Make percentage inputs unambiguous (either percent or fraction, never a confusing mix). If deriving `loan_percent_income`, visibly calculate it from loan amount/income or explain that it is a user-provided ratio. Avoid inconsistent duplicated inputs; a derived ratio based on entered amount/income is preferable if the model expects it.
3. On submit, display `Approved`/`Not approved` based on the class prediction, and `P(approved)` as a percent from `predict_proba` (multiply the positive-class probability by 100). Clearly name this a model-estimated probability, not a guarantee.
4. Use the same saved fitted pipeline for all app predictions; no separate scaler or manual encoder artifacts.
5. Include the Matplotlib approval-rate-by-credit-history chart in the app using the labeled training data; optionally also provide a saved chart in reports.
6. Add a compact model information section showing which selected model and validation metrics are used. Do not imply approval is a real lender decision.
7. Handle missing files, invalid data, schema mismatch, and model-not-trained state with clear messages; avoid raw stack traces in the UI.

## README Requirements

Write a polished portfolio README with:

- Project title and concise description
- Screenshot/demo placeholders only if actual images/demo links exist; do not fabricate them
- Key features and stack
- Dataset source link, 2024 date, synthetic data caveat, attribution, target, feature summary, and CSV size/storage note
- A clear architecture/tree summary
- Local setup (Windows PowerShell and macOS/Linux commands are useful)
- Exact command to train models and exact command to run Streamlit
- Explanation of preprocessing, the three model choices, split/CV strategy, metrics, and probability interpretation
- Description of the credit-history approval-rate chart
- Testing instructions if tests are added
- Limitations, privacy note (do not collect/store applicant data), and responsible-use note
- License only if a license file and dataset terms support the claim; do not invent rights. Preserve Kaggle dataset attribution/terms.

Do not mention university, course, homework, grading, assignment, or students. Do not claim clinical/financial deployment suitability, regulatory approval, or real-world validity.

## Acceptance Checklist

Before considering the migration complete:

- Search the entire active code/docs for old schema names (`ApplicantIncome`, `LoanAmount`, `Credit_History`, `Loan_Status`, etc.). Old names may occur only in explicitly labeled archive documentation/files.
- Confirm all 3 current CSV files are read from `data/raw/` and match the documented headers.
- Confirm preprocessing handles missing numeric and categorical values without leakage.
- Confirm the three models train and have a comparison table with required metrics.
- Confirm selected model saved as a single joblib pipeline and reloads successfully.
- Confirm app form input passes through that pipeline and renders class plus approval probability.
- Confirm approval-rate chart is grouped by credit-history length bands and rendered with Matplotlib.
- Confirm README commands and requirements are correct.
- Run the relevant tests and one local training/app smoke test; report exact outcomes and limitations.
- Keep raw CSV total size around 6.3 MB and avoid committing caches, virtual environments, processed duplicates, or large generated artifacts.

## Operating Instructions

First inspect the actual repository, current branch, git status, installed Python environment, and all existing files. Do not overwrite user work blindly. Preserve or explicitly explain any archive/removal decision. Implement end-to-end, run validation, fix issues, and summarize changed files plus the commands/results. Do not push or publish without explicit instruction.
