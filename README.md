# 🏦 Loan Default Risk Prediction

An end-to-end loan default-risk analysis with a polished Streamlit application, a reproducible three-model benchmark, and a generated technical report, using Kaggle's synthetic S4E10 loan dataset.
> 📖 **Full Technical Documentation:** For system architecture, data schemas, pipeline internals, and module references, see **GUIDE.md**.

<p align="center">
  <a href="https://www.python.org/"><img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white"></a>
  <a href="https://streamlit.io/"><img alt="Streamlit" src="https://img.shields.io/badge/App-Streamlit-FF4B4B?logo=streamlit&logoColor=white"></a>
  <a href="https://scikit-learn.org/"><img alt="scikit-learn" src="https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white"></a>
  <a href="https://www.kaggle.com/competitions/playground-series-s4e10"><img alt="Kaggle 2024 dataset" src="https://img.shields.io/badge/Dataset-Kaggle%202024-20BEFF?logo=kaggle&logoColor=white"></a>
</p>

> ⚠️ **Synthetic data demo:** Model estimates describe patterns in a synthetic Kaggle dataset. They are not real credit decisions and must not be used to approve or reject real loan applications.

<p align="center">
  <a href="#quick-navigation">🧭 Navigate</a> ·
  <a href="#app-preview">👀 Preview</a> ·
  <a href="#launch-the-app">🚀 Launch</a> ·
  <a href="#model-results">📊 Results</a> ·
  <a href="#project-map">🗂️ Project map</a> ·
  <a href="GUIDE.md">📖 Technical guide</a>
</p>

## Quick navigation

Use the links above to jump to the app preview, setup, model results, or repository map. For the full walkthrough, open [GUIDE.md](GUIDE.md).

## App preview

The screenshots are real captures from the running app. The prediction view is shown here; expand the panel below for the form and insights views.

<p align="center"><img src="reports/screenshots/02_prediction_result.png" alt="Loan Default Risk Studio showing an example prediction and probability" width="900"></p>

<details>
<summary>🖼️ View the applicant form and credit-history insights</summary>
<br>

**Applicant form**

![Loan Default Risk Studio applicant form](reports/screenshots/01_application_form.png)

**Credit history insights**

![Default-like rate chart by credit history](reports/screenshots/03_credit_history_insights.png)

</details>

## ✨ What this project does

Explore how applicant and loan attributes relate to loan default risk in the Kaggle Playground Series Season 4 Episode 10 data. The project combines data checks, leakage-aware preprocessing, model comparison, an interactive prediction interface, and a repeatable Word report.

| 🧩 Capability | What you can do |
|:--|:--|
| 📝 Applicant estimate | Enter an applicant profile and view the model's default-risk estimate and probability. |
| 📈 Credit history insight | Explore observed default-like rates across credit-history length bands. |
| 🧪 Model comparison | Compare Logistic Regression, Random Forest, and Gradient Boosting across five stratified holdouts. |
| 📓 Reproducible analysis | Run the notebook to inspect data quality, distributions, model metrics, and saved artifacts. |
| 📄 Report generation | Create a formatted Word report from the saved scores, charts, and app screenshots. |

## Launch the app

### Windows quick start

1. Clone or download this repository and open its folder in PowerShell or PyCharm.
2. Create the project environment and install the dependencies:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

3. Start the app by double-clicking **`run_app.bat`**, or run:

   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run frontend\app.py
   ```

On first launch, the app prepares a model automatically if its local model files are missing. Streamlit opens at `http://localhost:8501`. Stop it with **Ctrl+C** in the terminal.

> 💡 The notebook's final section can also open Loan Default Risk Studio. It checks whether the app is already running before starting another instance.

## 📓 Explore and reproduce the analysis

Open the notebook from the repository root:

```powershell
.\.venv\Scripts\python.exe -m notebook notebooks\Loan_Approval_Prediction.ipynb
```

Run its cells from top to bottom. The notebook writes the selected full-data pipeline and metadata to `models/`, evaluation summaries and figures to `reports/`, then offers an app launcher in its final section. The notebook is the source of the five-holdout benchmark results shown below.

## Model results

Metrics are the mean and standard deviation over five stratified 80/20 holdouts using seeds 42, 52, 62, 72, and 82. **F1** is the primary selection metric; mean ROC AUC breaks ties. Because these holdouts can overlap, their standard deviation describes sensitivity to the selected splits, not independent external validation.

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|:--|--:|--:|--:|--:|--:|
| 🌲 **Random Forest** | 0.9432 ± 0.0017 | 0.8258 ± 0.0101 | 0.7618 ± 0.0071 | **0.7925 ± 0.0057** | **0.9389 ± 0.0020** |
| 🚀 Gradient Boosting | 0.9407 ± 0.0018 | **0.8894 ± 0.0081** | 0.6661 ± 0.0089 | 0.7617 ± 0.0079 | 0.9303 ± 0.0033 |
| 📐 Logistic Regression | 0.8423 ± 0.0021 | 0.4697 ± 0.0041 | **0.8302 ± 0.0137** | 0.5999 ± 0.0059 | 0.9078 ± 0.0033 |

Random Forest was selected by mean F1. Gradient Boosting has the highest precision, while Logistic Regression has the highest recall. Since only about 14% of labeled rows are default-like, accuracy alone does not tell the whole story.

## 📄 Generate the Word report

After installing `requirements.txt`, run this from the repository root:

```powershell
.\.venv\Scripts\python.exe reports\report_generator.py
```

The report is saved as `reports/generated/loan_approval_model_report.docx`. It uses the saved model-comparison and credit-history CSVs, the charts in `reports/figures/`, and the PNGs in `reports/screenshots/`. Capture fresh screenshots and rerun the command after changing the app interface.

## Project map

```text
Loan-Approval-Prediction/
├── api/                         Reusable data, pipeline, and inference functions
├── data/raw/                    Kaggle source CSV files
├── frontend/                    Streamlit application
├── models/                      Local model and metadata outputs (Git-ignored)
├── notebooks/                   Single end-to-end analysis notebook
├── reports/
│   ├── figures/                 Notebook charts
│   ├── generated/               Generated Word report
│   ├── screenshots/             App images embedded in the report
│   ├── report_generator.py      Word report builder
│   └── *.csv                    Model and credit-history summaries
├── GUIDE.md                     Architecture, schemas, internals, and troubleshooting
├── README.md                    Project overview and quick start
├── requirements.txt             Python dependencies
└── run_app.bat                  Windows app launcher
```

See **[GUIDE.md](GUIDE.md)** for the detailed data dictionary, notebook walkthrough, API functions, model pipeline, generated artifacts, and troubleshooting steps.

## 🧭 Dataset and responsible use

The project uses [Kaggle Playground Series S4E10](https://www.kaggle.com/competitions/playground-series-s4e10), a synthetic loan default-risk dataset released for Kaggle's 2024 competition. The labeled training file contains **58,645 applications**. The target is `loan_status` (`1` = default-like, `0` = non-default-like); the row identifier `id` is excluded from modeling. The competition test CSV has no labels, so it is not used to calculate validation scores or select a model.

The supplied training CSV has no missing values. Median and most-frequent imputers are nevertheless part of the modeling pipeline so missing values can be handled consistently if they occur in future inputs. Class 1 rate charts are descriptive summaries of synthetic records and do not demonstrate cause and effect.

## ✅ Quick checks

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m compileall -q api frontend reports
```

For dependency setup, scripts, validation details, and known limitations, continue to **[GUIDE.md](GUIDE.md)**.


Interpretation note: Kaggle names the task Loan Approval Prediction. The related Credit Risk Dataset defines loan_status 1 as default and 0 as non-default. The synthetic data shows higher class 1 rates for worse grades and prior defaults. We retain the competition labels and use 'default-like' as an interpretation, not a verified real-world outcome. See https://www.openml.org/d/43454 and https://www.kaggle.com/competitions/playground-series-s4e10/data.
