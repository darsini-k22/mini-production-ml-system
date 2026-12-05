"""Builds the single-PDF assignment report from artifacts/*.json and figures.
Usage: python report/build_report.py --repo-url URL --name "Name" --student-id ID
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
ART, FIG = ROOT / "artifacts", ROOT / "artifacts" / "figures"


def J(n):
    return json.load(open(ART / n))


def arch_diagram(path):
    fig, ax = plt.subplots(figsize=(9, 4.2)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 50)

    def box(x, y, w, h, t, c="white"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4", fc=c, ec="#2d3748", lw=1))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=7.5)

    def arr(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", color="#2d3748", lw=1.1))
    ax.text(1, 48, "OFFLINE (training)", fontsize=8, weight="bold")
    box(1, 36, 17, 9, "Raw CSV\n(7,043 customers)")
    box(23, 36, 17, 9, "prepare_features\n+ stratified split\n60 / 20 / 20", "#f2f2f2")
    box(45, 36, 17, 9, "Fit preprocessor\n(TRAIN only)", "#f2f2f2")
    box(67, 36, 15, 9, "Train: LR, LightGBM\ntune on VAL;\ncost threshold", "#f2f2f2")
    box(86, 36, 13, 9, "artifacts/\n.joblib + JSON", "#f2f2f2")
    for a, b in [(18, 23), (40, 45), (62, 67), (82, 86)]:
        arr(a + .5, 40.5, b - .5, 40.5)
    ax.text(1, 29, "ONLINE / BATCH (serving)", fontsize=8, weight="bold")
    box(1, 16, 16, 9, "Client\nPOST /predict", "#f2f2f2")
    box(21, 16, 17, 9, "Pydantic schema\nvalidation (422)", "#f2f2f2")
    box(42, 16, 20, 9, "Predictor (shared core)\nprepare_features\n-> preprocessor -> model", "#f2f2f2")
    box(66, 16, 15, 9, "Response: prob,\nflag, mode,\nwarnings", "#f2f2f2")
    for a, b in [(17, 21), (38, 42), (62, 66)]:
        arr(a + .5, 20.5, b - .5, 20.5)
    arr(92.5, 36, 52, 25.5)
    box(1, 2, 20, 9, "Batch CLI\npredict_batch.py\n(CSV in, CSV out)", "#f2f2f2")
    arr(21.5, 6.5, 48, 15.5)
    box(44, 2, 17, 9, "Fallback ladder:\nheuristic -> prior", "#f2f2f2")
    arr(52, 15.5, 52, 11.5)
    box(66, 2, 32, 9, "Monitoring: latency log, PSI / KS drift,\nscore-distribution PSI, retrain trigger", "#f2f2f2")
    arr(73, 15.5, 80, 11.5)
    plt.tight_layout(); plt.savefig(path, dpi=170); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-url", default="https://github.com/darsini-k22/mini-production-ml-system")
    ap.add_argument("--name", default="Darsini")
    ap.add_argument("--student-id", default="2025em1200197")
    a = ap.parse_args()
    out_pdf = ROOT / f"MLME_Assignment_{a.student_id}_{a.name.replace(' ', '_')}.pdf"

    mt, mv, meta = J("metrics_test.json"), J("metrics_val.json"), J("metadata.json")
    bm, rb, dd = J("benchmark.json"), J("robustness.json"), J("drift_demo.json")
    arch = FIG / "architecture.png"; arch_diagram(arch)

    ss = getSampleStyleSheet()
    B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9.4, leading=12.6, spaceAfter=4)
    H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=14, spaceBefore=8, spaceAfter=4, textColor=colors.black)
    H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=11, spaceBefore=6, spaceAfter=2, textColor=colors.black)
    CAP = ParagraphStyle("CAP", parent=B, fontSize=8, textColor=colors.grey, alignment=TA_CENTER)
    TT = ParagraphStyle("TT", parent=ss["Title"], fontSize=22, leading=27, textColor=colors.black)
    CENTER = ParagraphStyle("C", parent=B, alignment=TA_CENTER, fontSize=11, leading=15)
    BUL = ParagraphStyle("BUL", parent=B, leftIndent=12, bulletIndent=2)
    link = f'<a href="{a.repo_url}" color="blue">{a.repo_url}</a>'

    def bl(items):
        return [Paragraph(t, BUL, bulletText="\u2022") for t in items]

    def img(p, w):
        from PIL import Image as PI
        iw, ih = PI.open(p).size
        return Image(str(p), width=w, height=w * ih / iw)

    def table(rows, widths, hdr=True):
        t = Table(rows, colWidths=widths, repeatRows=1)
        st = [("FONTSIZE", (0, 0), (-1, -1), 8), ("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#b0b0b0")),
              ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
        if hdr:
            st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f0f0f0")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.black),
                   ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
        t.setStyle(TableStyle(st)); return t

    sel = mt["selected_model"]; m = mt[sel]
    lo, hi = mt["selected_pr_auc_ci95"]
    sv, bq, bc = bm["api_sequential"], bm["api_concurrent_8"], bm["batch"]
    fb = bm["api_fallback_sequential"]
    S = []
    # ---- Title page
    S += [Spacer(1, 2.2 * cm), Paragraph("BITS Pilani WILP - ML Model Engineering", CENTER),
          Paragraph("Design &amp; Build a Mini Production ML System", TT),
          Paragraph("Customer Churn Prediction (Option A): leak-free pipeline, REST and batch serving, profiling and drift monitoring", CENTER),
          Spacer(1, .8 * cm),
          Paragraph(f"<b>Student:</b> {a.name} &nbsp;&nbsp; <b>ID:</b> {a.student_id}", CENTER),
          Paragraph("Graded Assignment 1 (20 marks)", CENTER), Spacer(1, .6 * cm),
          Paragraph("<b>Public code repository:</b>", CENTER), Paragraph(link, CENTER), Spacer(1, 1 * cm)]
    S.append(Paragraph("Executive summary", H1))
    S.append(Paragraph(
        f"This project turns the IBM Telco churn dataset (7,043 customers, {mt['test_prevalence']*100:.1f}% churners) into a small but complete production system. "
        f"A class-weighted LightGBM model, selected on validation PR-AUC, reaches <b>PR-AUC {m['pr_auc']:.3f}</b> on a held-out test set "
        f"(95% bootstrap CI {lo:.3f}-{hi:.3f}), against 0.265 for a prior-only model and {mt['heuristic_rules']['pr_auc']:.3f} for an interpretable rule baseline. "
        f"With a cost-optimised threshold the expected retention cost falls from {mt['cost_never_flag']:.2f} (no action) to {m['cost_per_customer']:.2f} per customer, a "
        f"{(1-m['cost_per_customer']/mt['cost_never_flag'])*100:.0f}% reduction. The model is served by a validated FastAPI service (p50 {sv['p50_ms']:.0f} ms, p99 {sv['p99_ms']:.0f} ms) "
        f"and a vectorised batch CLI (about {bc['records_per_sec']/1000:.0f}k records/s), with PSI/KS drift monitoring and a three-level fallback ladder.", B))
    S.append(PageBreak())

    # ---- 1
    S.append(Paragraph("1. Problem Formulation, Ingestion and Leak-Free Splitting", H1))
    S.append(Paragraph("1.1 Business objective and scope", H2))
    S.append(Paragraph(
        "A telecom operator wants to identify subscribers likely to cancel before the next billing cycle so that a retention offer can be targeted. "
        "The target is binary (Churn = Yes). Inputs are 18 account and service attributes: three numeric (tenure, monthly charges, total charges) and fifteen categorical "
        "(contract, internet service, payment method, add-on services, household flags). <b>Serving paradigm:</b> a periodic batch scoring run is the primary use "
        "(a weekly retention campaign), complemented by an online endpoint for call-centre or app look-ups of one customer at a time.", B))
    S.append(Paragraph("1.2 Partitioning strategy", H2))
    S.append(Paragraph(
        f"The dataset is a single snapshot with no event timestamp (tenure is account age, not a calendar index), so a temporal cutoff cannot be constructed. "
        f"A cross-sectional <b>stratified 60/20/20 split</b> is therefore used ({meta['n_train']:,} train, {meta['n_val']:,} validation, {mt['n_test']:,} test), preserving the churn rate in every partition "
        f"(verified by a unit test). Validation drives model selection, early stopping and threshold choice; the test set is touched exactly once, by the evaluation script. "
        "In a live deployment the same design would switch to a time cutoff on the snapshot date.", B))
    S.append(Paragraph("1.3 Leakage audit", H2))
    S += bl([
        "All imputers, the scaler and the one-hot encoder are fitted on the training partition only and merely applied elsewhere; a test confirms the scaler statistics equal the training-set statistics, not the full-data ones.",
        "customerID is excluded from features. 'gender' is also excluded as a protected attribute with no business justification, and the API rejects it.",
        "Eleven blank TotalCharges values (all new customers with zero tenure) are converted to missing and median-imputed from training data.",
        "Residual risk, stated openly: TotalCharges is roughly tenure times monthly charges and tenure is measured at snapshot time. Both are legitimate at scoring time for active customers, but a churned customer's totals stop growing, so real-world performance should be confirmed with a time-based back-test.",
    ])
    S.append(Paragraph("2. Preprocessing, Baseline and Model Engineering", H1))
    S.append(Paragraph("2.1 Preprocessing and baselines", H2))
    S.append(Paragraph(
        "Numeric features are median-imputed and standardised; categoricals are mode-imputed and one-hot encoded with unseen categories ignored. One cleaning routine "
        "is shared by training, the API and the batch CLI, which removes train/serve skew. Two baselines set the floor: a <b>prior-only dummy</b> (PR-AUC equals prevalence) and an "
        "<b>interpretable rule score</b> that adds points for month-to-month contract, tenure under 12 (or 24) months, fibre internet, electronic-check payment and no tech support.", B))
    S.append(Paragraph("2.2 Models and imbalance handling", H2))
    S.append(Paragraph(
        f"Logistic regression (balanced class weights, C tuned on validation) and LightGBM were trained. LightGBM uses a positive-class weight of {meta['scale_pos_weight']:.2f} "
        f"(negatives divided by positives) rather than oversampling, with 30 random-search configurations and early stopping on validation average precision "
        f"(best: {meta['lightgbm_params']['num_leaves']} leaves, learning rate {meta['lightgbm_params']['learning_rate']}, {meta['lightgbm_params']['best_iteration']} trees). "
        f"{sel.replace('lightgbm','LightGBM')} was selected by validation PR-AUC ({mv['lightgbm']['pr_auc']:.3f} versus {mv['logistic_regression']['pr_auc']:.3f} for logistic regression).", B))
    S.append(Paragraph("2.3 Metric justification and business cost", H2))
    S.append(Paragraph(
        "Accuracy is misleading with 26.5% churners (a model that never flags anyone scores 73.5%). <b>PR-AUC</b> is the headline, threshold-free metric because the positive class "
        "is the minority and the campaign cares about precision among flagged customers. <b>F1-macro</b> and <b>Recall at Precision 0.60</b> complement it. The operating threshold is chosen on "
        "validation by minimising expected cost, assuming (an explicit assumption) that a missed churner costs 5 units of lost margin while a wasted retention offer costs 1 unit.", B))
    rows = [["Model (test set)", "PR-AUC", "ROC-AUC", "F1-macro", "Recall@P0.6", "Precision", "Recall", "Cost/cust."]]
    for k, lab in [("dummy_prior", "Prior-only dummy"), ("heuristic_rules", "Rule baseline"), ("logistic_regression", "Logistic regression"), ("lightgbm", "LightGBM (selected)")]:
        x = mt[k]
        rows.append([lab, f"{x['pr_auc']:.3f}", f"{x['roc_auc']:.3f}", f"{x['f1_macro']:.3f}", f"{x['recall_at_precision_60']:.3f}",
                     f"{x['precision']:.3f}", f"{x['recall']:.3f}", f"{x['cost_per_customer']:.3f}"])
    S.append(KeepTogether([table(rows, [3.6 * cm, 1.7 * cm, 1.8 * cm, 1.8 * cm, 2.1 * cm, 1.8 * cm, 1.6 * cm, 2.0 * cm]),
                           Paragraph(f"Table 1. Held-out test results (n = {mt['n_test']:,}). Reference costs: never flag {mt['cost_never_flag']:.3f}, flag everyone {mt['cost_flag_all']:.3f}.", CAP)]))
    S.append(Paragraph("2.4 Interpretation", H2))
    S.append(Paragraph(
        f"LightGBM beats the rule baseline by {m['pr_auc']-mt['heuristic_rules']['pr_auc']:.2f} PR-AUC and the prior-only model by more than 2x. "
        f"Its edge over logistic regression ({mt['logistic_regression']['pr_auc']:.3f}) lies inside the bootstrap interval, so the two are statistically close; LightGBM was kept because it won on validation. "
        f"At the chosen threshold ({m['threshold']:.2f}) it catches {m['recall']*100:.0f}% of churners ({m['tp']} of {m['tp']+m['fn']}) at {m['precision']*100:.0f}% precision. "
        f"This is deliberately recall-heavy, since a missed churner costs five times a wasted offer, and it cuts cost by {(1-m['cost_per_customer']/mt['cost_flag_all'])*100:.0f}% versus flagging everyone. "
        "Top drivers are month-to-month contract (31% of gain), tenure, charges, and missing online security or tech support. "
        "Probabilities from a class-weighted model are not calibrated, so use them for ranking and thresholding.", B))
    S.append(KeepTogether([Table([[img(FIG / "pr_curve.png", 7.6 * cm), img(FIG / "confusion_matrix.png", 5.6 * cm)]], colWidths=[8.4 * cm, 6.6 * cm]),
                           Paragraph("Figure 1. Precision-recall curves (left) and confusion matrix at the selected threshold (right), test set.", CAP)]))

    # ---- 3
    S.append(Paragraph("3. Production System Architecture and Inference", H1))
    S.append(img(arch, 16.2 * cm))
    S.append(Paragraph("Figure 2. Architecture: offline training exports versioned artifacts; online and batch paths share one inference core.", CAP))
    S += bl([
        "<b>Decoupled artifacts.</b> The fitted preprocessor, model and a metadata file (threshold, features, known categories, versions, drift reference) are loaded once at start-up.",
        "<b>Online path.</b> FastAPI with GET /health, POST /predict and POST /predict/batch. Pydantic checks types and ranges and rejects unknown fields (HTTP 422); the service returns 503 if artifacts failed to load. Responses carry model version, scoring mode and warnings.",
        "<b>Batch path.</b> A chunked, vectorised CLI scores unseen CSV files, keeps customerID, logs rows and rec/s, and exits with code 2 (bad input) or 3 (scoring failure).",
        "<b>Quality gates.</b> 24 automated tests cover schemas, splits, leakage, missing and unseen values, fallback, the API, the batch CLI and drift metrics.",
    ])

    # ---- 4
    S.append(Paragraph("4. Operational Analysis, Profiling and Drift Monitoring", H1))
    S.append(Paragraph("4.1 Empirical profiling", H2))
    S.append(Paragraph("Measured on a local single-worker uvicorn server (CPU only): 500 timed requests after 30 warm-up requests, using real test-set records over HTTP.", B))
    rows = [["Scenario", "p50 ms", "p95 ms", "p99 ms", "Throughput", "Errors"],
            ["API, sequential (1 client)", f"{sv['p50_ms']:.1f}", f"{sv['p95_ms']:.1f}", f"{sv['p99_ms']:.1f}", f"{sv['throughput_rps']:.0f} req/s", str(sv["errors"])],
            ["API, 8 concurrent clients", f"{bq['p50_ms']:.1f}", f"{bq['p95_ms']:.1f}", f"{bq['p99_ms']:.1f}", f"{bq['throughput_rps']:.0f} req/s", str(bq["errors"])],
            ["API, fallback mode", f"{fb['p50_ms']:.1f}", f"{fb['p95_ms']:.1f}", f"{fb['p99_ms']:.1f}", f"{fb['throughput_rps']:.0f} req/s", str(fb["errors"])],
            [f"Batch, {bc['rows']:,} rows in-process", "-", "-", "-", f"{bc['records_per_sec']:,.0f} rec/s", "0"]]
    S.append(table(rows, [5.2 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm, 2.9 * cm, 1.5 * cm]))
    S.append(Paragraph("Table 2. Latency percentiles and throughput.", CAP))
    S.append(Paragraph(
        f"A single prediction takes about {sv['p50_ms']:.0f} ms, mostly pandas and transformer overhead rather than tree inference. "
        f"Batch scoring is over a thousand times faster per record, so the campaign workload uses the batch path. "
        f"With 8 concurrent clients, throughput stays near {bq['throughput_rps']:.0f} req/s and latency rises about eight-fold: one worker is the bottleneck, so production should run several workers.", B))
    S.append(Paragraph("4.2 Robustness and edge cases", H2))
    short = {"Baseline valid record": "Baseline valid record", "Missing TotalCharges": "Missing TotalCharges", "Missing tenure and Contract": "Missing tenure and Contract",
             "Only customerID supplied": "Only customerID supplied", "Unseen category (Contract='Lifetime')": "Unseen Contract value", "Unseen payment method": "Unseen PaymentMethod value",
             "Extreme but plausible MonthlyCharges=999": "MonthlyCharges = 999 (extreme)", "Extreme tenure=500 (out of range)": "tenure = 500 (impossible)", "Negative MonthlyCharges": "Negative MonthlyCharges",
             "Wrong type: tenure='abc'": "Wrong type (tenure = text)", "Unknown extra field": "Unknown extra field", "Model scoring failure injected": "Injected model failure"}
    rows = [["Case", "HTTP", "Outcome"]] + [[short[r["case"]], str(r["http_status"]), r["outcome"].replace("rejected (422 validation error)", "Rejected with clear 422 error")] for r in rb]
    S.append(table(rows, [6 * cm, 1.3 * cm, 7.5 * cm]))
    S.append(Paragraph("Table 3. Edge-case behaviour of POST /predict. Warnings flag imputed or unseen values in the response.", CAP))
    S.append(Paragraph("Missing and unseen values are imputed or encoded as all-zero indicators and flagged in the response. Impossible input is rejected before it reaches the model.", B))
    S.append(Paragraph("4.3 Drift monitoring blueprint", H2))
    cf, df_ = dd["control_test"], dd["simulated_drift"]
    S += bl([
        "<b>Data drift (daily or per batch).</b> Compare each feature with training reference statistics: PSI on decile bins for numerics and on category shares for categoricals, plus the two-sample Kolmogorov-Smirnov test for numerics. Thresholds: PSI 0.10 warn, PSI 0.25 alert; KS statistic above 0.10 with p below 0.01 alert; any unseen category or missing-rate jump alerts.",
        "<b>Prediction drift.</b> PSI of the score distribution against training scores, and the daily flagged-customer rate versus expectation.",
        "<b>Concept drift.</b> True churn labels arrive a billing cycle late, so PR-AUC and cost per customer are recomputed on matured cohorts monthly; a relative PR-AUC drop above 10% for two consecutive cohorts raises an alert.",
        "<b>System metrics.</b> Per-request latency (p50/p95/p99), error-rate by status code, 422 rate, fallback-mode share, and throughput. Alert if p99 exceeds 100 ms, 5xx exceeds 1%, or fallback share exceeds 1% over 15 minutes.",
        "<b>Retraining trigger.</b> Automated retraining is queued when two or more features alert, or score PSI alerts, or concept drift fires; a new model is promoted only if it beats the incumbent on a fresh validation window.",
    ])
    S.append(Paragraph(
        f"<b>Demonstration.</b> On untouched test data the monitor stays quiet ({cf['n_alert']} alerts, score PSI {cf['score_psi']:.3f}). On a simulated scenario (25% price rise, a younger customer base, more month-to-month contracts) "
        f"tenure (PSI {df_['features']['tenure']['psi']:.2f}) and MonthlyCharges (PSI {df_['features']['MonthlyCharges']['psi']:.2f}) alert, score PSI rises to {df_['score_psi']:.3f} (warning) and the retrain trigger fires.", B))
    S.append(img(FIG / "drift_psi.png", 8.4 * cm))
    S.append(Paragraph("Figure 3. Feature PSI: control versus simulated drift.", CAP))
    S.append(Paragraph("4.4 Fallback and reliability", H2))
    S.append(Paragraph(
        "Scoring degrades along a ladder: (1) the model; (2) if scoring fails, the rule-based score with its own validation-tuned threshold; (3) if that also fails, the training churn rate as a constant prior. "
        "Every response states its scoring mode, so degradation is visible. If artifacts fail to load, /health reports degraded and prediction endpoints return 503.", B))

    # ---- 5, 6
    S.append(Paragraph("5. Limitations and Future Work", H1))
    S += bl([
        "No timestamps exist, so the split is stratified rather than temporal, and the reported figures cannot reveal time-based degradation.",
        "The 5:1 cost ratio is an assumption; the threshold should be re-derived from real margin and offer-cost data. The model is not probability-calibrated.",
        "The dataset is small (about 1,400 test rows), giving a PR-AUC interval of roughly +/-0.05; model differences below that are not meaningful.",
        "Latency was measured on a development machine with one worker. Next steps: multi-worker load tests, a model registry and CI pipeline, calibration, and scheduled drift jobs.",
    ])
    S.append(Paragraph("6. Code Repository and Reproduction", H1))
    S.append(Paragraph(f"<b>Public repository:</b> {link}", B))
    S.append(Paragraph(
        "The repository holds all source code, serialized artifacts, tests, a pinned requirements.txt, an optional Dockerfile and a README with the commands to reproduce every number in this report. "
        "Dataset: IBM Telco Customer Churn (in the data folder).", B))

    SimpleDocTemplate(str(out_pdf), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                      title="MLME Assignment - Churn Production ML System", author=a.name).build(S)
    print(out_pdf)


if __name__ == "__main__":
    sys.exit(main())
