"""
Data Drift Observability
Redesigned with reusable enterprise components.
"""

import pandas as pd
import streamlit as st

from ml_pipeline_monitor.core.auth import can_run_pipeline, current_role, render_auth_controls
from ml_pipeline_monitor.services.app_service import initialize_application
from ml_pipeline_monitor.services.drift_service import (
    get_dataset_options,
    list_drift_reports,
    run_drift_and_persist,
)
from ml_pipeline_monitor.utils.ui_theme import (
    apply_ui_theme,
    component_alert_card,
    component_health_score,
    component_insight_panel,
    component_kpi_card,
    page_header,
    render_section_title,
    render_sidebar_nav,
    render_spacer,
    render_summary_table,
    render_top_navbar,
    safe_render,
)

# ---------------------------------------------------------------------------
# Shell setup
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Data Drift | ML Monitor", layout="wide")
initialize_application()
apply_ui_theme()

render_top_navbar(user_role=current_role())

with st.sidebar:
    render_sidebar_nav()
    st.divider()
    render_auth_controls()


def _render_page():
    # ---------------------------------------------------------------------------
    # Logic & Execution
    # ---------------------------------------------------------------------------
    dataset_options = get_dataset_options()

    col_title, col_actions = st.columns([4, 1])
    with col_title:
        page_header("Data Observability", "Distribution shift analysis using Kolmogorov-Smirnov and PSI.")
    with col_actions:
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        dataset_label = st.selectbox("Target Dataset", list(dataset_options.keys()))
        dataset_key = dataset_options[dataset_label]

    c1, c2 = st.columns([1, 2], gap="large")

    with c1:
        render_section_title("Perturbation Settings")
        st.markdown('<div class="ui-card">', unsafe_allow_html=True)
        noise = st.slider("Signal Noise", 0.0, 2.0, 0.5)
        shift = st.slider("Mean Offset", 0.0, 1.0, 0.0)
        alpha = st.select_slider("Confidence (α)", [0.01, 0.05, 0.10], 0.05)

        if st.button("Run Drift Scan", type="primary", use_container_width=True, disabled=not can_run_pipeline()):
            with st.spinner("Analyzing distributions..."):
                payload = run_drift_and_persist(
                    dataset_label=dataset_label,
                    dataset_key=dataset_key,
                    noise_level=noise,
                    mean_shift=shift,
                    alpha=alpha,
                )
                st.session_state["active_drift"] = payload["report"]
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        report = st.session_state.get("active_drift")
        if report:
            render_section_title("Overall Distribution Health")
            score = int(100 - (min(report["average_psi"] * 2, 1) * 100))
            component_health_score(score, label="STABLE" if score > 75 else "DRIFTED")
        else:
            component_alert_card("No active report. Configure and run a drift scan to begin monitoring.", tone="info")

    # ---------------------------------------------------------------------------
    # Statistical Deep Dive
    # ---------------------------------------------------------------------------
    if report:
        render_spacer("md")
        # KPI Row
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            component_kpi_card("Analyzed", str(report["features_analyzed"]), "Dimensions")
        with k2:
            component_kpi_card(
                "Drifted",
                str(report["features_drifted"]),
                "Flagged",
                tone="danger" if report["features_drifted"] > 0 else "success",
            )
        with k3:
            component_kpi_card(
                "Avg PSI",
                f"{report['average_psi']:.4f}",
                "Stability Index",
                tone="warning" if report["average_psi"] > 0.1 else "success",
            )
        with k4:
            component_kpi_card(
                "Severity",
                report["overall_severity"].upper(),
                "Platform Risk",
                tone="danger" if report["overall_severity"] == "critical" else "success",
            )

        render_spacer("md")
        t_feat, t_hist = st.tabs(["Feature Stability", "Analysis History"])

        with t_feat:
            col_list, col_insights = st.columns([2, 1], gap="medium")
            with col_list:
                feat_df = pd.DataFrame(report["feature_results"])
                feat_df.columns = [c.replace("_", " ").title() for c in feat_df.columns]
                render_summary_table(feat_df, columns=["Feature", "Severity", "Psi", "P Value"], sort_by="Psi")
            with col_insights:
                significant = int((feat_df["Severity"] == "significant").sum())
                moderate = int((feat_df["Severity"] == "moderate").sum())
                insights = [
                    f"{significant} feature(s) at significant severity, {moderate} at moderate.",
                    f"Average PSI across {report['features_analyzed']} feature(s): {report['average_psi']:.4f}.",
                ]
                insights.append(
                    "Drift exceeds the configured threshold — consider retraining."
                    if report["overall_drift"]
                    else "Drift is within the configured threshold; no action required."
                )
                component_insight_panel(insights)

        with t_hist:
            history = list_drift_reports(limit=15)
            if history:
                h_df = pd.DataFrame(history)
                h_df.columns = [c.replace("_", " ").title() for c in h_df.columns]
                render_summary_table(h_df, columns=["Dataset", "Features Drifted", "Drift Score", "Created At"])

    # ---------------------------------------------------------------------------
    # Paired threshold comparison (ml-4)
    # Shows both confusion matrices side by side (0.05 vs 0.25) on identical
    # case-level inputs, with false alarms per 100 control cases and missed
    # shifts per 100 shifted cases.
    # ---------------------------------------------------------------------------
    render_spacer("md")
    render_section_title("Paired Threshold Comparison (0.05 vs 0.25)")
    st.markdown(
        "Comparing two alert thresholds on **identical case-level inputs**. "
        "Each case is scored once; both thresholds are then applied to the same "
        "scores. The lower threshold cannot reduce positive predictions on "
        "fixed scores."
    )

    # Build synthetic case-level data for the paired comparison (exploratory,
    # separate from frozen evaluation numbers).
    import numpy as np

    rng = np.random.default_rng(42)
    n_control = 100
    n_shifted = 50

    # Control cases: scores clustered near 0 (no drift)
    control_scores = rng.normal(0.02, 0.015, n_control)
    control_scores = np.clip(control_scores, 0.0, 1.0)

    # Shifted cases: scores clustered near 0.15 (drift present)
    shifted_scores = rng.normal(0.15, 0.04, n_shifted)
    shifted_scores = np.clip(shifted_scores, 0.0, 1.0)

    # Build case list
    cases = []
    for i, s in enumerate(control_scores):
        cases.append({"id": f"ctrl-{i}", "score": float(s), "label": False})
    for i, s in enumerate(shifted_scores):
        cases.append({"id": f"shift-{i}", "score": float(s), "label": True})

    from scripts.drift_score import compare_thresholds_on_identical_cases

    comparison = compare_thresholds_on_identical_cases(cases, 0.05, 0.25)

    ta = comparison["threshold_a"]  # 0.05
    tb = comparison["threshold_b"]  # 0.25

    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        render_section_title("Threshold 0.05 (lower = more sensitive)")
        component_kpi_card("TP", str(ta["tp"]), "True Positives")
        component_kpi_card("FP", str(ta["fp"]), "False Positives")
        component_kpi_card("TN", str(ta["tn"]), "True Negatives")
        component_kpi_card("FN", str(ta["fn"]), "False Negatives")
        component_kpi_card("Precision", str(ta["precision"]), "")
        component_kpi_card("Recall", str(ta["recall"]), "")
        component_kpi_card("F1", str(ta["f1"]), "")
        component_kpi_card("FPR", str(ta["fpr"]), "FP / (FP+TN)")

    with col_b:
        render_section_title("Threshold 0.25 (higher = more conservative)")
        component_kpi_card("TP", str(tb["tp"]), "True Positives")
        component_kpi_card("FP", str(tb["fp"]), "False Positives")
        component_kpi_card("TN", str(tb["tn"]), "True Negatives")
        component_kpi_card("FN", str(tb["fn"]), "False Negatives")
        component_kpi_card("Precision", str(tb["precision"]), "")
        component_kpi_card("Recall", str(tb["recall"]), "")
        component_kpi_card("F1", str(tb["f1"]), "")
        component_kpi_card("FPR", str(tb["fpr"]), "FP / (FP+TN)")

    render_spacer("md")
    render_section_title("Trade-off Summary")
    n_control_total = n_control
    n_shifted_total = n_shifted

    false_alarms_per_100_control = (
        (tb["fp"] - ta["fp"]) / n_control_total * 100
    ) if n_control_total > 0 else 0.0
    missed_shifts_per_100_shifted = (
        (tb["fn"] - ta["fn"]) / n_shifted_total * 100
    ) if n_shifted_total > 0 else 0.0

    k1, k2, k3 = st.columns(3, gap="large")
    with k1:
        component_kpi_card(
            "Recall Change",
            f"{comparison['recall_difference']:+.4f}",
            "0.25 minus 0.05",
            tone="danger" if comparison["recall_difference"] < 0 else "success",
        )
    with k2:
        component_kpi_card(
            "FPR Change",
            f"{comparison['fpr_difference']:+.4f}",
            "0.25 minus 0.05",
            tone="success" if comparison["fpr_difference"] < 0 else "danger",
        )
    with k3:
        component_kpi_card(
            "F1 Change",
            f"{comparison['f1_difference']:+.4f}",
            "0.25 minus 0.05",
            tone="success" if comparison["f1_difference"] > 0 else "danger",
        )

    st.markdown(
        f"""
        **Trade-offs (measured on {comparison['n_cases']} identical cases):**

        - Lowering the threshold from 0.25 to 0.05 detects
          **{comparison['newly_detected_shifts']} additional shift(s)** but triggers
          **{comparison['newly_triggered_false_alarms']} additional false alarm(s)**.
        - False alarms per 100 control cases: **{false_alarms_per_100_control:.1f}**
          (going from 0.25 → 0.05 increases false alarms).
        - Missed shifts per 100 shifted cases: **{missed_shifts_per_100_shifted:.1f}**
          (going from 0.05 → 0.25 increases missed shifts).
        - Lower threshold does not reduce positives:
          **{comparison['lower_threshold_not_reducing_positives']**.

        Neither threshold dominates: the choice depends on the relative cost of
        false alarms vs. missed shifts (see the paired comparison CLI for the
        full breakdown).
        """
    )

st.divider()


safe_render("Data Drift", _render_page)
