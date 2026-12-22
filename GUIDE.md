# 📖 Technical Guide

> 🧭 **Quick navigation:** Start with [README.md](README.md) for the overview and quick start. Use this guide for the repository map, dataset schema, notebook workflow, model pipeline, app behavior, report generation, and troubleshooting. Dependencies are listed in [requirements.txt](requirements.txt).

## Contents

1. [Project at a glance](#1-project-at-a-glance)
2. [Repository map](#2-repository-map)
3. [Architecture and data flow](#3-architecture-and-data-flow)
4. [Dataset and schema](#4-dataset-and-schema)
5. [Notebook walkthrough](#5-notebook-walkthrough)
6. [Preprocessing and model design](#6-preprocessing-and-model-design)
7. [Validation and results](#7-validation-and-results)
8. [Prediction service](#8-prediction-service)
9. [Streamlit application](#9-streamlit-application)
10. [Reports, charts, and generated files](#10-reports-charts-and-generated-files)
11. [Environment and everyday commands](#11-environment-and-everyday-commands)
12. [Verification and troubleshooting](#12-verification-and-troubleshooting)
13. [Interpretation, limitations, and responsible use](#13-interpretation-limitations-and-responsible-use)

---

## 1. Project at a glance

> [!NOTE]
> The source competition is Kaggle's 2024 S4E10 loan-prediction challenge. The training records are synthetic, so the model output is an experiment on generated data rather than a real credit assessment.

Loan Default Risk Prediction is a local machine-learning project built around Kaggle's **Playground Series Season 4, Episode 10** competition. The source competition is from 2024, within the required 2019–2026 publication window. Its loan records are synthetic and based on an older source dataset; the notebook and app describe results as synthetic-data patterns, not real underwriting outcomes.

The repository provides four connected workflows:

| Workflow | Entry point | Outcome |
|:--|:--|:--|
| 🧹 Inspect and prepare data | `notebooks/Loan_Approval_Prediction.ipynb` | Schema checks, quality summary, exploratory charts, and prepared model inputs |
| 🧪 Compare classifiers | Same notebook | Five repeated stratified holdouts for three models and a selected pipeline |
| 🏦 Estimate an application | `frontend/app.py` | Form-based class 1 and model-estimated class 1 probability |
| 📄 Build a project report | `reports/report_generator.py` | A formatted Word report assembled from current project outputs |

The repository keeps training and inference separate. The notebook is the detailed evaluation path; the API module contains reusable functions; Streamlit is the user interface. If no serialized model exists, the service has a fallback training path so the app can start on a fresh local checkout.

## 2. Repository map

> [!TIP]
> Start with the notebook for the five-run benchmark, or start with `frontend/app.py` to explore the saved model in the interactive interface.

| Path | Purpose | Details |
|:--|:--|:--|
| `README.md` | Project landing page | Overview, quick start, benchmark summary, screenshots, and report command |
| `GUIDE.md` | Technical documentation | This guide: design, data contracts, internals, and operations |
| `requirements.txt` | Python packages | Notebook, data science, Streamlit, and Word-report dependencies; versions are not pinned |
| `run_app.bat` | Windows launcher | Runs Streamlit with the repository's `.venv` Python interpreter |
| `data/raw/train.csv` | Labeled source data | Includes applicant features and `loan_status` |
| `data/raw/test.csv` | Competition test data | Has the same predictors but no `loan_status`; not used for validation |
| `data/raw/sample_submission.csv` | Kaggle submission example | Shows the expected competition submission columns; not required by the app |
| `notebooks/Loan_Approval_Prediction.ipynb` | Analysis and benchmark | Single end-to-end notebook, including a final app launcher section |
| `api/prediction_service.py` | Prediction and training functions | Data loading, preprocessing/model factories, model persistence, and one-row prediction |
| `api/__init__.py` | Python package marker | Allows clean imports from `api` |
| `frontend/app.py` | Streamlit application | Profile form, model summary, prediction result, and credit-history chart |
| `models/` | Local model artifacts | `.joblib` pipeline and JSON metadata are created locally and Git-ignored |
| `reports/model_comparison.csv` | Evaluation summary | Mean and standard deviation for each score and model |
| `reports/credit_history_default_rates.csv` | Chart source table | Default-like share and application count for each credit-history band |
| `reports/figures/` | Notebook figures | Target balance, model metrics, confusion matrix, and credit-history chart |
| `reports/screenshots/` | App snapshots | Three PNG views included in the generated Word report |
| `reports/report_generator.py` | Word report builder | Reads project metrics/data/images and writes a `.docx` report |
| `reports/generated/` | Generated report output | Contains `loan_approval_model_report.docx` after report generation |

The local `.venv/`, Python caches, IDE settings, and saved model files are intentionally excluded from Git. The source CSVs and notebook are stored in the project so the workflow can be reproduced from the repository.

## 3. Architecture and data flow

> [!IMPORTANT]
> The diagram separates offline experimentation from live inference: the report generator assembles saved artifacts and does not train the live prediction model.

The flow below shows how the labeled data reaches the fitted model, the app, and the report. The report uses the saved benchmark and insight artifacts; it does not train or score applicants.

```mermaid
flowchart TD
    D["data/raw/train.csv<br/>58,645 labeled rows"] --> N["notebooks/Loan_Approval_Prediction.ipynb<br/>EDA · five holdouts · final refit"]
    N --> C["reports/*.csv and reports/figures/*.png"]
    N --> M["models/loan_approval_pipeline.joblib<br/>models/loan_approval_metadata.json"]
    D --> F["api/prediction_service.py<br/>fallback training if artifacts are absent"]
    M --> F
    U["Applicant inputs in Streamlit"] --> A["frontend/app.py"]
    A --> F
    F --> R["Predicted class and class 1 probability"]
    C --> G["reports/report_generator.py"]
    S["reports/screenshots/*.png"] --> G
    G --> W["reports/generated/loan_approval_model_report.docx"]
```

### Design choices

- **One fitted preprocessing pipeline:** imputation, scaling, and category encoding are fitted with the classifier and saved together. The app therefore applies the same transformations used in training.
- **No ID leakage:** the `id` field identifies a row and is not an applicant predictor.
- **Unknown category tolerance:** `OneHotEncoder(handle_unknown="ignore")` keeps inference from failing if a category not seen during fitting is supplied.
- **Cold-start support:** `load_or_train_model()` loads the saved model and metadata when possible; otherwise it trains the fallback model set using the included training CSV.
- **Descriptive insight separation:** the credit-history chart summarizes labeled data directly. It is not a model explanation and does not imply a causal effect.

## 4. Dataset and schema

> [!WARNING]
> Kaggle's competition `test.csv` has no labels. Do not use it to claim accuracy or other ground-truth metrics.

### Source and target

The source is [Kaggle Playground Series S4E10](https://www.kaggle.com/competitions/playground-series-s4e10), Kaggle's 2024 Loan Approval Prediction competition. `train.csv` contains **58,645 labeled applications**. `test.csv` is unlabeled, and `sample_submission.csv` is a format example. The project uses the training file for model development; it does not pretend the unlabeled test set has known outcomes.

The classification target is `loan_status`:

| Value | Meaning |
|--:|:--|
| `0` | Non-default-like |
| `1` | Default-like; positive class for reported precision, recall, F1, and probability |

The observed training default-like rate is approximately **14.2%**, so the target classes are imbalanced. The training CSV currently has zero missing cells. Imputers remain in the pipeline as a robust, consistent preparation step in case missing values occur in future data.

### Column schema

| Column | Type | Meaning / observed categories | Used by model? |
|:--|:--|:--|:--:|
| `id` | Integer | Competition row identifier | No |
| `person_age` | Integer | Applicant age in years | Yes |
| `person_income` | Integer | Applicant annual income | Yes |
| `person_home_ownership` | Category | `RENT`, `MORTGAGE`, `OWN`, `OTHER` | Yes |
| `person_emp_length` | Decimal | Employment length in years | Yes |
| `loan_intent` | Category | `DEBTCONSOLIDATION`, `EDUCATION`, `HOMEIMPROVEMENT`, `MEDICAL`, `PERSONAL`, `VENTURE` | Yes |
| `loan_grade` | Category | Grades `A` through `G` | Yes |
| `loan_amnt` | Integer | Requested loan amount | Yes |
| `loan_int_rate` | Decimal | Interest rate | Yes |
| `loan_percent_income` | Decimal | Loan amount as a share of annual income | Yes |
| `cb_person_default_on_file` | Category | `N` or `Y` previous-default indicator | Yes |
| `cb_person_cred_hist_length` | Integer | Credit history length in years | Yes |
| `loan_status` | Integer | Binary outcome `0` or `1`; present only in training data | Target |

The model uses **11 predictor columns**: 7 numeric and 4 categorical. The complete raw training schema has 13 columns (including `id` and target); the test schema has 12 columns (including `id`, without the target).

### Credit-history bands

The descriptive chart uses these bands from `cb_person_cred_hist_length`: **0–4**, **5–9**, **10–14**, **15–19**, and **20 or more years**. The project reports each band's share of positive `loan_status` rows and its application count. The values are generated from labeled training rows and saved in `reports/credit_history_default_rates.csv`.

## 5. Notebook walkthrough

> [!NOTE]
> Run the notebook from top to bottom. The preprocessor, metric table, figures, model, and metadata are built across successive sections.

The notebook is the single source for the full five-run benchmark. Run cells in order from a project environment with the dependencies installed.

| Notebook section | Work performed | Main outputs |
|:--|:--|:--|
| **01 · Question, source, and setup** | Imports packages, locates the repository paths, reads the Kaggle train/test CSVs, and states the target and synthetic-data caveat. | In-memory data frames and project paths |
| **02 · Data quality and target balance** | Checks expected columns and binary target, summarizes dtypes, missingness and unique counts, counts duplicate rows, and measures class balance. | `reports/figures/target_distribution.png` |
| **03 · Applicant and credit-history patterns** | Summarizes default-like rates by credit-history band and income group. | `reports/credit_history_default_rates.csv` and `reports/figures/credit_history_default_rate.png` |
| **04 · Preprocessing and holdout setup** | Excludes `id`, declares 7 numeric and 4 categorical features, and creates an 80/20 stratified seed-42 holdout for initial model fitting and diagnostics. | `X`, `y`, holdout rows, and a fresh preprocessor factory |
| **05 · Logistic Regression** | Fits a balanced linear baseline and reports classification metrics. | Baseline metrics and fitted pipeline |
| **06 · Random Forest** | Fits a bagged-tree model with depth/leaf constraints and balanced subsampling weights. | Candidate metrics and fitted pipeline |
| **07 · Gradient Boosting** | Fits a shallow sequential boosting model. | Candidate metrics and fitted pipeline |
| **08 · Five-run comparison** | Clones each candidate and fits it on five stratified 80/20 splits with seeds 42, 52, 62, 72, and 82; summarizes means and standard deviations. | `reports/model_comparison.csv`, `reports/figures/model_comparison.png`, and `reports/figures/selected_model_confusion_matrix.png` |
| **09 · Final refit and saved outputs** | Selects by mean F1, ROC AUC tie-break, refits the winner on all labeled rows, and writes the pipeline and metadata. | `models/loan_approval_pipeline.joblib`, `models/loan_approval_metadata.json`, and report CSVs |
| **10 · Open the app** | Detects an existing Streamlit health endpoint or starts Streamlit with the project interpreter, then opens the local page. | `http://localhost:8501` |

The seed-42 holdout is used for a confusion matrix and the initial single-split example. That example row is not an independent test observation after the final model is refitted on all training rows. The five-run table, not that example, is the benchmark summary used in the README.

## 6. Preprocessing and model design

> [!TIP]
> The supplied training CSV currently has no missing cells. The imputers are still part of each pipeline so the same inference path can handle missing values if they appear later.

### Feature groups

**Numeric (7):** `person_age`, `person_income`, `person_emp_length`, `loan_amnt`, `loan_int_rate`, `loan_percent_income`, and `cb_person_cred_hist_length`.

**Categorical (4):** `person_home_ownership`, `loan_intent`, `loan_grade`, and `cb_person_default_on_file`.

### Transformations

| Branch | Steps in order | Reason |
|:--|:--|:--|
| Numeric | Median imputation → `StandardScaler` | Median is robust to skew/outliers; scaling is useful for Logistic Regression and keeps transformations reproducible. |
| Categorical | Most-frequent imputation → one-hot encoding with unknown values ignored | Turns labels into model inputs while allowing categories not observed during fitting. |

The `ColumnTransformer` combines both branches. A new preprocessor is made for each candidate pipeline, so transformations are fitted only on the relevant training partition and not on that partition's validation rows.

### Candidate estimators

| Model | Key configured parameters | Purpose |
|:--|:--|:--|
| Logistic Regression | `max_iter=1500`, `class_weight="balanced"`, `random_state=42` | Linear baseline; balanced weights help account for the minority class 1. |
| Random Forest | 120 trees, `max_depth=14`, `min_samples_leaf=4`, `class_weight="balanced_subsample"`, `n_jobs=-1` | Averages constrained trees to capture nonlinear feature combinations. |
| Gradient Boosting | 140 estimators, `learning_rate=0.06`, `max_depth=2`, `subsample=0.85` | Adds shallow trees sequentially to improve on earlier errors. |

All candidates receive the same raw predictors and their own equivalent preprocessing pipeline. The selected notebook pipeline is refitted on all 58,645 labeled training rows before saving.

## 7. Validation and results

> [!IMPORTANT]
> These are five repeated 80/20 stratified holdouts, not five-fold cross-validation. Their validation sets may overlap, so interpret the standard deviations as split sensitivity.

### Validation procedure

The notebook uses **five repeated stratified holdouts**, not five-fold cross-validation. Every run makes a fresh 80/20 train/validation split of the full labeled training set with stratification and one seed from `[42, 52, 62, 72, 82]`. Candidate models are cloned before each run. For each model and metric the notebook stores the mean and standard deviation across the five runs.

Selection rule: highest **mean F1**, using mean **ROC AUC** only as a tie-breaker. Validation rows can overlap across runs; the reported standard deviation therefore reflects this chosen split procedure and is not an external generalization guarantee. The competition test file has no labels and is not included in these scores.

### Latest recorded comparison

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|:--|--:|--:|--:|--:|--:|
| **Random Forest** | 0.9432 ± 0.0017 | 0.8258 ± 0.0101 | 0.7618 ± 0.0071 | **0.7925 ± 0.0057** | **0.9389 ± 0.0020** |
| Gradient Boosting | 0.9407 ± 0.0018 | **0.8894 ± 0.0081** | 0.6661 ± 0.0089 | 0.7617 ± 0.0079 | 0.9303 ± 0.0033 |
| Logistic Regression | 0.8423 ± 0.0021 | 0.4697 ± 0.0041 | **0.8302 ± 0.0137** | 0.5999 ± 0.0059 | 0.9078 ± 0.0033 |

The selected model is **Random Forest**. The minority class and the metric tradeoffs make F1, precision, recall, and ROC AUC useful companions to accuracy. The probabilities in the UI are model estimates; probability calibration is not assessed in this project.

## 8. Prediction service

> [!NOTE]
> The project exposes service functions from `api/prediction_service.py`; it does not define the class-based `PredictionService` API shown in some generic project templates.

`api/prediction_service.py` exposes functions rather than a `PredictionService` class. The app imports these functions directly.

| Function / constant | Responsibility |
|:--|:--|
| `NUMERIC_FEATURES`, `CATEGORICAL_FEATURES`, `FEATURE_COLUMNS` | The canonical inference feature names and ordering |
| `load_training_data()` | Reads `data/raw/train.csv` and checks that the expected model columns and target are present |
| `credit_history_default_rates(data=None)` | Calculates grouped default-like rates from the provided data or labeled training CSV |
| `_make_preprocessor()` | Constructs the numeric/categorical transformation pipelines |
| `_make_models()` | Creates the three classifier pipelines with shared preprocessing design |
| `_train_and_save()` | Makes a single stratified seed-42 holdout, evaluates all models, selects by holdout F1 then ROC AUC, refits the selected estimator on all rows, and saves pipeline and metadata |
| `load_or_train_model()` | Loads the `.joblib` and JSON artifacts where possible; otherwise invokes `_train_and_save()` |
| `estimate_application(application, pipeline=None)` | Builds a one-row DataFrame in `FEATURE_COLUMNS` order and returns `(predicted_class, class_one_probability)` for positive class 1 |

### Important distinction in model metadata

The notebook writes the **five-holdout** metrics into model metadata. The fallback path in the API uses a **single seed-42 holdout** so a fresh app can bootstrap without running the notebook; its metadata sets the standard deviation to zero for that one split. If you need the full benchmark for the app or report, run the notebook before launching the app so its notebook-trained model and five-run metadata are present.

The saved `.joblib` contains the full scikit-learn `Pipeline`, including its fitted preprocessing. The JSON sidecar records the selected model, feature list, target, validation metrics, dataset size, default-like rate, random seed, and dataset label.

## 9. Streamlit application

> [!TIP]
> The class 1 probability comes from the selected classifier's positive-class `predict_proba()` output. The app does not adjust the decision threshold or persist applicant entries.

`frontend/app.py` sets the page title and wide layout, applies the visual theme, then requests a cached model bundle through Streamlit's `@st.cache_resource`. The first model load may train the fallback if artifacts are missing or unreadable.

### Applicant form

The form exposes applicant age, annual income, employment length, home ownership, loan purpose, grade, requested amount, interest rate, credit-history length, and previous-default indicator. The displayed loan-to-income ratio is calculated as:

```text
loan_percent_income = requested loan amount / annual income
```

The ratio is calculated and displayed while the applicant completes the form, then included with the 10 directly selected values to make the 11-feature model row. The app guards annual income with a positive minimum so the division is defined.

### Prediction result

After **Estimate default risk** is submitted, `estimate_application()` calls the model's `predict()` and `predict_proba()`. The app presents the predicted class as **Default-like** or **Non-default-like**, shows the class 1 probability as a percentage and progress bar, and states that this is not a guarantee or lender decision. The predicted class follows the classifier's default threshold; the app does not offer a threshold slider.

### Dataset insights

The second tab charts the training data's observed default-like rate for each credit-history band and displays the overall default-like share and labeled row count. This view comes from `credit_history_default_rates()` and the labeled CSV; it is a descriptive population summary, not an applicant-specific explanation.

The UI itself is in `frontend/app.py`; the project does not implement a separate web API server. The `api/` directory is a Python service module imported by Streamlit.

## 10. Reports, charts, and generated files

> [!IMPORTANT]
> Refresh the notebook outputs and screenshots before generating the Word report if the model results or app appearance has changed.

### Evaluation outputs

| Output | Created by | Contents |
|:--|:--|:--|
| `reports/model_comparison.csv` | Notebook | One row per classifier; mean and standard deviation columns for five metrics |
| `reports/credit_history_default_rates.csv` | Notebook | Band, default-like rate, and application count |
| `reports/figures/target_distribution.png` | Notebook | Target class counts and shares |
| `reports/figures/credit_history_default_rate.png` | Notebook | Credit-history and income analysis plots |
| `reports/figures/model_comparison.png` | Notebook | Mean F1 and ROC AUC with standard-deviation error bars |
| `reports/figures/selected_model_confusion_matrix.png` | Notebook | Seed-42 holdout confusion matrix for the selected candidate |

### App screenshots and Word report

`reports/screenshots/` currently contains:

1. `01_application_form.png` — applicant form with example defaults.
2. `02_prediction_result.png` — the same form with its submitted model estimate.
3. `03_credit_history_insights.png` — the app's dataset-insights tab and chart.

Generate or refresh the Word report from the project root:

```powershell
.\.venv\Scripts\python.exe reports\report_generator.py
```

The generator reads `reports/model_comparison.csv`, `reports/credit_history_default_rates.csv`, `data/raw/train.csv`, optional model metadata, available chart files, and any of the three named screenshot files. It writes `reports/generated/loan_approval_model_report.docx`. If screenshots are absent, report generation still works and writes a short note instead. Re-capture snapshots after meaningful UI changes so the document does not show a stale interface.

The generated model (`models/*.joblib`) and metadata (`models/*.json`) are local derived artifacts and are excluded from Git. The CSV/PNG analysis outputs, screenshots, source code, and generated `.docx` are in the normal repository tree unless changed in `.gitignore`.

## 11. Environment and everyday commands

> [!TIP]
> Run the commands from the repository root and use the project's `.venv` interpreter in both PyCharm and Jupyter.

### Create and install the environment

From the project root in Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --prefix .venv --name loan-approval --display-name "Python (Loan Approval)"
```

Select **`.venv\Scripts\python.exe`** as the PyCharm interpreter and the **Python (Loan Approval)** kernel in Jupyter if it is listed. The checked-in requirements are intentionally not version-pinned; exact reproducibility can vary across future package releases.

### Common commands

| Task | PowerShell command |
|:--|:--|
| Launch the app | `\.venv\Scripts\python.exe -m streamlit run frontend\app.py` |
| Open the notebook | `\.venv\Scripts\python.exe -m notebook notebooks\Loan_Approval_Prediction.ipynb` |
| Rebuild the Word report | `\.venv\Scripts\python.exe reports\report_generator.py` |
| Check dependency consistency | `\.venv\Scripts\python.exe -m pip check` |
| Compile project Python files | `\.venv\Scripts\python.exe -m compileall -q api frontend reports` |

`run_app.bat` is the double-click equivalent for launching Streamlit. All paths in the code are resolved relative to the repository files, but run the documented commands from the repository root for clarity.

## 12. Verification and troubleshooting

> [!NOTE]
> A clean dependency check confirms package compatibility; it does not replace running the notebook, submitting an app profile, and opening the generated report.

### Verification checklist

- **Dependencies:** `pip check` should finish with `No broken requirements found.`
- **Python syntax:** `compileall` should exit without errors.
- **Notebook:** open `notebooks/Loan_Approval_Prediction.ipynb`, run all cells, and confirm the score CSVs, figures, and local model artifacts are refreshed.
- **App:** load the home page, submit an example profile, and confirm a class and probability are shown; open **Dataset insights** and confirm the credit-history chart renders.
- **Report:** run `reports/report_generator.py`; confirm `reports/generated/loan_approval_model_report.docx` exists and opens in Word.
- **Data:** keep the source headers unchanged; notebook schema assertions intentionally stop if unexpected columns appear.

### Common issues

| Symptom | Likely cause | Fix |
|:--|:--|:--|
| `Project environment not found` from `run_app.bat` | `.venv` has not been created | Follow the environment setup above, then retry. |
| Missing package import | Dependencies were installed outside the project interpreter | Install with `\.venv\Scripts\python.exe -m pip install -r requirements.txt`. |
| Missing training data | App or notebook cannot find `data/raw/train.csv` | Restore the CSV at that exact repository-relative path. |
| Missing/malformed feature or target column | Dataset is a different version or was renamed | Use the matching Kaggle files or update schema lists and the guide together. |
| App shows model preparation error | CSV missing/invalid or model package issue | Read the displayed error, verify the training CSV and run `pip check`. The app trains automatically only when it can load valid training data. |
| Port 8501 is already in use | Another Streamlit instance is still running | Stop that instance with Ctrl+C or use its open browser page. |
| Report is missing a chart or screenshot | Corresponding asset is absent | Run the notebook for figures and save screenshots in `reports/screenshots/` with the documented names, then rerun the generator. |
| PyCharm/Jupyter uses a different interpreter | Project environment was not selected | Set the interpreter/kernel to `.venv\Scripts\python.exe` / `Python (Loan Approval)`. |

## 13. Interpretation, limitations, and responsible use

> [!CAUTION]
> Do not use this demonstration to make real loan approvals, rejections, or credit decisions.

- **Synthetic records:** the Kaggle competition data is synthetic. Relationships can differ from real borrower populations and real lending policy.
- **Imbalanced target:** only about 14.2% of labeled rows are default-like; accuracy can look high while obscuring minority-class errors.
- **Model probability:** the value shown by `predict_proba()` is a model output. This project does not include a calibration study, confidence interval for an individual applicant, or explanation of the particular decision.
- **Validation scope:** scores come from repeated stratified holdouts on the competition training file. The unlabeled competition test file is not a source of reported ground-truth metrics.
- **Association is not causation:** credit-history and income charts show group-level patterns in the synthetic training data; they do not establish that changing an attribute causes a different outcome.
- **No real lending use:** the app is an educational/portfolio-style demonstration and should not be used to make actual credit decisions.
- **Input handling:** applicant data is submitted to the local Streamlit process and is not persisted by the application code.

---

📚 **Reference:** Kaggle, [Loan Approval Prediction — Playground Series S4E10](https://www.kaggle.com/competitions/playground-series-s4e10).


Interpretation note: Kaggle names the task Loan Approval Prediction. The related Credit Risk Dataset defines loan_status 1 as default and 0 as non-default. The synthetic data shows higher class 1 rates for worse grades and prior defaults. We retain the competition labels and use 'default-like' as an interpretation, not a verified real-world outcome. See https://www.openml.org/d/43454 and https://www.kaggle.com/competitions/playground-series-s4e10/data.
