"""Build a concise, evidence based Word report from project outputs."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
SCREENSHOTS = REPORTS / "screenshots"
OUTPUT = REPORTS / "generated" / "loan_approval_model_report.docx"
COMPARISON = REPORTS / "model_comparison.csv"
CREDIT_RATES = REPORTS / "credit_history_default_rates.csv"
TRAIN_DATA = ROOT / "data" / "raw" / "train.csv"
METADATA = ROOT / "models" / "loan_approval_metadata.json"

NAVY = "17324D"
TEAL = "167C80"
PALE = "EAF4F4"
GRAY = "536575"


def _shade(cell, fill: str) -> None:
    properties = cell._tc.get_or_add_tcPr()
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), fill)
    properties.append(shading)


def _set_cell(cell, text: str, *, bold: bool = False, color: str = NAVY) -> None:
    cell.text = str(text)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    for paragraph in cell.paragraphs:
        paragraph.paragraph_format.space_after = Pt(3)
        for run in paragraph.runs:
            run.bold = bold
            run.font.name = "Aptos"
            run.font.size = Pt(9)
            run.font.color.rgb = RGBColor.from_string(color)


def _add_table(document: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Light Shading Accent 1"
    for index, header in enumerate(headers):
        _set_cell(table.rows[0].cells[index], header, bold=True, color="FFFFFF")
        _shade(table.rows[0].cells[index], NAVY)
    for row in rows:
        cells = table.add_row().cells
        for index, value in enumerate(row):
            _set_cell(cells[index], value)
    document.add_paragraph().paragraph_format.space_after = Pt(2)


def _add_picture(document: Document, path: Path, caption: str, width: float = 6.2) -> None:
    if not path.exists():
        return
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run().add_picture(str(path), width=Inches(width))
    label = document.add_paragraph(caption)
    label.alignment = WD_ALIGN_PARAGRAPH.CENTER
    label.paragraph_format.space_after = Pt(10)
    for run in label.runs:
        run.italic = True
        run.font.size = Pt(8)
        run.font.color.rgb = RGBColor.from_string(GRAY)


def build_report(output_path: Path = OUTPUT) -> Path:
    """Generate a report using the checked-in evaluation and dataset artifacts."""
    if not COMPARISON.exists() or not CREDIT_RATES.exists() or not TRAIN_DATA.exists():
        missing = [str(path.relative_to(ROOT)) for path in (COMPARISON, CREDIT_RATES, TRAIN_DATA) if not path.exists()]
        raise FileNotFoundError("Required report inputs are missing: " + ", ".join(missing))

    comparison = pd.read_csv(COMPARISON)
    credit_rates = pd.read_csv(CREDIT_RATES)
    data = pd.read_csv(TRAIN_DATA)
    metadata = json.loads(METADATA.read_text(encoding="utf-8")) if METADATA.exists() else {}
    selected = metadata.get("selected_model") or comparison.sort_values("F1_mean", ascending=False).iloc[0]["Model"]
    selected_row = comparison.loc[comparison["Model"] == selected].iloc[0]
    feature_count = len(metadata.get(
        "feature_columns",
        [column for column in data.columns if column not in {"id", "loan_status"}],
    ))

    document = Document()
    section = document.sections[0]
    section.top_margin = Inches(0.7)
    section.bottom_margin = Inches(0.7)
    section.left_margin = Inches(0.78)
    section.right_margin = Inches(0.78)
    styles = document.styles
    styles["Normal"].font.name = "Aptos"
    styles["Normal"].font.size = Pt(9.5)
    styles["Normal"].font.color.rgb = RGBColor.from_string(NAVY)
    styles["Normal"].paragraph_format.space_after = Pt(6)
    report_title_style = styles.add_style("Report Title", WD_STYLE_TYPE.PARAGRAPH)
    report_title_style.base_style = styles["Normal"]
    report_title_style.font.name = "Aptos Display"
    report_title_style.font.color.rgb = RGBColor.from_string(NAVY)
    report_title_style.font.size = Pt(25)
    report_title_style.font.bold = False
    report_title_style.paragraph_format.space_after = Pt(2)
    for style_name in ("Heading 1", "Heading 2"):
        styles[style_name].font.name = "Aptos Display"
        styles[style_name].font.color.rgb = RGBColor.from_string(TEAL if style_name == "Heading 1" else NAVY)

    title = document.add_paragraph(style="Report Title")
    title.add_run("Loan Default Risk Model Report")
    document.add_paragraph("Authors: Numan Muhammad Ali and Wajeeha Malik")
    title.paragraph_format.space_after = Pt(2)
    subtitle = document.add_paragraph("Kaggle Playground Series S4E10 · Model evaluation and application overview")
    for run in subtitle.runs:
        run.font.size = Pt(10)
        run.font.color.rgb = RGBColor.from_string(GRAY)
    document.add_paragraph(f"Generated {date.today().strftime('%B %d, %Y')}")

    document.add_heading("Executive summary", level=1)
    p = document.add_paragraph()
    p.add_run(f"{selected} is the selected classifier, with a mean F1 score of {selected_row['F1_mean']:.3f} "
              f"and mean ROC AUC of {selected_row['ROC AUC_mean']:.3f} across the recorded validation runs. ")
    p.add_run(f"The training dataset contains {len(data):,} labeled applications and an observed default-like rate of "
              f"{data['loan_status'].mean():.1%}. The Streamlit application accepts an applicant profile and displays "
              "a model probability alongside descriptive credit-history insights.")
    for run in p.runs:
        run.font.size = Pt(10)

    document.add_heading("1. Data and preparation", level=1)
    document.add_paragraph(
        "The project uses the Kaggle Playground Series Season 4 Episode 10 synthetic loan dataset. "
        "Numeric missing values are imputed with the training median, categorical missing values with the most "
        "frequent category, and categorical features are one-hot encoded. Numeric features are standardized "
        "inside the model pipeline. Keeping these steps within the pipeline ensures the same transformations "
        "are applied during validation and prediction."
    )
    _add_table(document, ["Dataset measure", "Value"], [
        ["Training applications", f"{len(data):,}"],
        ["Input features", str(feature_count)],
        ["Observed default-like share", f"{data['loan_status'].mean():.1%}"],
        ["Missing training cells", f"{int(data.isna().sum().sum()):,}"],
    ])
    document.add_paragraph("Target interpretation: Kaggle titles the competition Loan Approval Prediction. Related Credit Risk Dataset documentation defines 1 as default and 0 as non-default. The synthetic data shows a similar pattern, but the competition labels do not independently verify real defaults. This report calls class 1 default-like and retains the original labels. Sources: https://www.openml.org/d/43454 and https://www.kaggle.com/competitions/playground-series-s4e10/data")
    _add_picture(document, FIGURES / "target_distribution.png", "Figure 1. Target distribution in the labeled training data.")

    document.add_heading("2. Model comparison", level=1)
    document.add_paragraph(
        "Three classifiers were evaluated using the saved repeated holdout summary. F1 balances precision and recall; "
        "ROC AUC measures ranking quality across possible thresholds. Class 1 is interpreted as default-like based on related source documentation and observed patterns; the synthetic labels are retained unchanged."
    )
    rows = []
    for _, row in comparison.sort_values("F1_mean", ascending=False).iterrows():
        rows.append([
            str(row["Model"]),
            f"{row['Accuracy_mean']:.3f} ± {row['Accuracy_std']:.3f}",
            f"{row['Precision_mean']:.3f} ± {row['Precision_std']:.3f}",
            f"{row['Recall_mean']:.3f} ± {row['Recall_std']:.3f}",
            f"{row['F1_mean']:.3f} ± {row['F1_std']:.3f}",
            f"{row['ROC AUC_mean']:.3f} ± {row['ROC AUC_std']:.3f}",
        ])
    _add_table(document, ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC AUC"], rows)
    _add_picture(document, FIGURES / "model_comparison.png", "Figure 2. Mean validation scores across the three classifiers.")
    _add_picture(document, FIGURES / "selected_model_confusion_matrix.png", "Figure 3. Confusion matrix for the selected classifier.")

    document.add_heading("3. Credit history insight", level=1)
    document.add_paragraph(
        "The chart summarizes observed default-like rates across credit-history bands in the training data. "
        "These are descriptive associations within synthetic records; they should not be interpreted as causal effects "
        "or as rules for real credit decisions."
    )
    credit_rows = [[str(row.credit_history_band), f"{row.default_rate:.1%}", f"{int(row.applications):,}"]
                   for row in credit_rates.itertuples(index=False)]
    _add_table(document, ["Credit history", "Default-like rate", "Applications"], credit_rows)
    _add_picture(document, FIGURES / "credit_history_default_rate.png", "Figure 4. Default-like rate by credit-history band.")

    document.add_heading("4. Application walkthrough", level=1)
    document.add_paragraph(
        "The local application provides an interactive applicant form, a default-risk estimate with probability, and a "
        "dataset-insights view. Each image below is generated from the running application when a corresponding "
        "screenshot is available."
    )
    screenshot_captions = [
        ("01_application_form.png", "Figure 5. Applicant profile form before submission."),
        ("02_prediction_result.png", "Figure 6. Example prediction result and probability."),
        ("03_credit_history_insights.png", "Figure 7. Application insight chart by credit-history band."),
    ]
    found_screenshots = False
    for filename, caption in screenshot_captions:
        screenshot = SCREENSHOTS / filename
        if screenshot.exists() and (SCREENSHOTS / "risk_ui_verified.txt").exists():
            _add_picture(document, screenshot, caption, width=6.1)
            found_screenshots = True
    if not found_screenshots:
        document.add_paragraph("Current risk-interface screenshots have not been verified. Save PNG files in reports/screenshots using the figure names above and rerun the generator.")

    document.add_heading("5. Use and limitations", level=1)
    document.add_paragraph(
        "This application is a portfolio demonstration based on synthetic data, not a lending or underwriting system. "
        "Its probability reflects the fitted model and this dataset, not a calibrated guarantee for a real applicant. "
        "The training records are imbalanced, so accuracy alone can hide errors on class 1; review the "
        "precision, recall, confusion matrix, and threshold behavior together before drawing conclusions."
    )
    document.add_paragraph(
        "Rebuild this document after updating the model-comparison CSV, credit-history summary, figures, or screenshots. "
        "Run from the repository root with: python reports/report_generator.py"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    document.save(output_path)
    return output_path


if __name__ == "__main__":
    print(f"Report written to {build_report()}")
