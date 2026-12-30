"""InsurePredict AI — Single-Page Yearly Insurance Calculator Dashboard.

Built from InsurePredict_AI_(2).ipynb using ColumnTransformer + GradientBoostingRegressor.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import plotly.express as px
import streamlit as st

from ml_pipeline import (
    NOTEBOOK_DESCRIBE_STATS,
    NOTEBOOK_METRICS,
    SAMPLE_CUSTOMER,
    TARGET_COLUMN,
    VALID_GENDERS,
    VALID_REGIONS,
    VALID_SMOKERS,
    assess_risk_tier,
    classify_bmi,
    compute_what_if_scenarios,
    discover_local_files,
    evaluate_model_on_split,
    extract_csv_from_zip,
    load_and_clean_dataset,
    load_model,
    predict_single,
    train_and_evaluate,
)

WORKSPACE_DIR = Path(
    os.environ.get("INSUREPREDICT_WORKSPACE", str(Path(__file__).resolve().parent))
)

st.set_page_config(
    page_title="InsurePredict AI — Yearly Insurance Calculator",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def inject_custom_css() -> None:
    """Apply clean, theme-adaptive styling for the yearly insurance hero card."""
    st.markdown(
        """
        <style>
        .hero-card {
            background: linear-gradient(135deg, rgba(14, 116, 144, 0.14), rgba(37, 99, 235, 0.10));
            border: 1px solid rgba(56, 189, 248, 0.35);
            border-radius: 14px;
            padding: 1.5rem 1.7rem;
            margin-bottom: 1rem;
        }
        .hero-label {
            font-size: 0.85rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            opacity: 0.85;
            margin-bottom: 0.25rem;
        }
        .hero-value {
            font-size: 2.75rem;
            font-weight: 800;
            line-height: 1.15;
            margin: 0.2rem 0;
        }
        .hero-sub {
            font-size: 0.98rem;
            opacity: 0.88;
            margin-top: 0.4rem;
        }
        .badge {
            display: inline-block;
            padding: 0.24rem 0.7rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-right: 0.4rem;
            margin-top: 0.5rem;
        }
        .badge-success { background: rgba(16, 185, 129, 0.18); color: #10b981; border: 1px solid rgba(16, 185, 129, 0.4); }
        .badge-info    { background: rgba(59, 130, 246, 0.18); color: #3b82f6; border: 1px solid rgba(59, 130, 246, 0.4); }
        .badge-warning { background: rgba(245, 158, 11, 0.18); color: #f59e0b; border: 1px solid rgba(245, 158, 11, 0.4); }
        .badge-danger  { background: rgba(239, 68, 68, 0.18); color: #ef4444; border: 1px solid rgba(239, 68, 68, 0.4); }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    """Initialize form inputs and model/dataset holders."""
    defaults: dict[str, Any] = {
        "model": None,
        "model_source_label": None,
        "model_error": None,
        "df_cleaned": None,
        "evaluation": None,
        "input_age": SAMPLE_CUSTOMER["Age"],
        "input_gender": SAMPLE_CUSTOMER["Gender"],
        "input_bmi": SAMPLE_CUSTOMER["BMI"],
        "input_children": SAMPLE_CUSTOMER["Children"],
        "input_smoker": SAMPLE_CUSTOMER["Smoker"],
        "input_region": SAMPLE_CUSTOMER["Region"],
        "bootstrapped": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def sync_workspace_resources(force_retrain: bool = False) -> None:
    """Load the saved model and/or dataset from the workspace, training if needed."""
    discovered = discover_local_files(WORKSPACE_DIR)
    csv_path = discovered["csv_path"]
    zip_path = discovered["zip_path"]
    model_path = discovered["model_path"]

    if csv_path is None and zip_path is not None:
        try:
            csv_path = extract_csv_from_zip(zip_path, WORKSPACE_DIR / "dataset")
        except Exception as exc:
            st.session_state["model_error"] = f"Could not extract archive.zip: {exc}"

    if csv_path is not None:
        try:
            df_cleaned, _ = load_and_clean_dataset(csv_path)
            st.session_state["df_cleaned"] = df_cleaned
        except Exception as exc:
            st.session_state["model_error"] = f"Dataset load error: {exc}"

    loaded_model = None
    if model_path is not None and not force_retrain:
        try:
            loaded_model = load_model(model_path)
            st.session_state["model"] = loaded_model
            st.session_state["model_source_label"] = model_path.name
            st.session_state["model_error"] = None
        except Exception as exc:
            st.session_state["model_error"] = f"Failed to load {model_path.name}: {exc}"

    df_cleaned = st.session_state.get("df_cleaned")
    if df_cleaned is not None and (loaded_model is None or force_retrain):
        target_pkl = WORKSPACE_DIR / "insurance_model.pkl"
        model, evaluation = train_and_evaluate(df_cleaned, save_path=target_pkl)
        st.session_state["model"] = model
        st.session_state["evaluation"] = evaluation
        st.session_state["model_source_label"] = "GradientBoostingRegressor (trained)"
        st.session_state["model_error"] = None
    elif loaded_model is not None and df_cleaned is not None:
        st.session_state["evaluation"] = evaluate_model_on_split(loaded_model, df_cleaned)


def render_optional_sidebar() -> None:
    """Keep optional model management tucked in the collapsed sidebar."""
    with st.sidebar:
        st.header("⚙️ Model Controls")
        if st.session_state["model"] is not None:
            st.success(f"Active Model: {st.session_state['model_source_label']}")
        else:
            st.warning("Model not loaded")

        if st.session_state["model_error"]:
            st.error(st.session_state["model_error"])

        uploaded_files = st.file_uploader(
            "Replace `insurance_model.pkl`, `insurance.csv`, or `archive.zip`",
            type=["pkl", "csv", "zip"],
            accept_multiple_files=True,
        )
        if uploaded_files and st.button("Apply Uploaded Files", type="primary", width="stretch"):
            try:
                for uf in uploaded_files:
                    raw_bytes = uf.getvalue()
                    suffix = Path(uf.name).suffix.lower()
                    if suffix == ".pkl":
                        (WORKSPACE_DIR / "insurance_model.pkl").write_bytes(raw_bytes)
                    elif suffix == ".csv":
                        dataset_dir = WORKSPACE_DIR / "dataset"
                        dataset_dir.mkdir(parents=True, exist_ok=True)
                        (dataset_dir / "insurance.csv").write_bytes(raw_bytes)
                    elif suffix == ".zip":
                        (WORKSPACE_DIR / "archive.zip").write_bytes(raw_bytes)
                        extract_csv_from_zip(raw_bytes, WORKSPACE_DIR / "dataset")
                sync_workspace_resources(force_retrain=False)
                st.rerun()
            except Exception as exc:
                st.error(f"Could not process file: {exc}")

        if st.button(
            "🔄 Retrain Model",
            disabled=st.session_state["df_cleaned"] is None,
            width="stretch",
        ):
            sync_workspace_resources(force_retrain=True)
            st.rerun()


def load_sample_profile() -> None:
    """Reset form inputs to the sample customer from InsurePredict_AI_(2).ipynb."""
    st.session_state["input_age"] = SAMPLE_CUSTOMER["Age"]
    st.session_state["input_gender"] = SAMPLE_CUSTOMER["Gender"]
    st.session_state["input_bmi"] = SAMPLE_CUSTOMER["BMI"]
    st.session_state["input_children"] = SAMPLE_CUSTOMER["Children"]
    st.session_state["input_smoker"] = SAMPLE_CUSTOMER["Smoker"]
    st.session_state["input_region"] = SAMPLE_CUSTOMER["Region"]


def render_single_page_calculator() -> None:
    """Render the single-page customer form and overall yearly insurance prediction."""
    model = st.session_state["model"]
    evaluation = st.session_state.get("evaluation")

    st.title("🏥 InsurePredict AI — Yearly Insurance Calculator")
    st.caption(
        "Enter the required customer details below to predict the overall yearly insurance charge."
    )

    left_col, right_col = st.columns([1.0, 1.25], gap="large")

    with left_col:
        st.subheader("👤 Required Customer Details")
        st.button(
            "Load Sample Customer (Age 25, Non-Smoker)",
            on_click=load_sample_profile,
        )

        age = st.slider("Age (years)", min_value=18, max_value=90, key="input_age")

        bmi_mode = st.radio(
            "BMI Input Mode",
            options=["Direct BMI", "Calculate from Height & Weight"],
            horizontal=True,
        )
        if bmi_mode == "Calculate from Height & Weight":
            c_h, c_w = st.columns(2)
            with c_h:
                height_cm = st.number_input("Height (cm)", min_value=120.0, max_value=230.0, value=172.0, step=0.5)
            with c_w:
                weight_kg = st.number_input("Weight (kg)", min_value=35.0, max_value=220.0, value=78.4, step=0.5)
            bmi = round(weight_kg / ((height_cm / 100.0) ** 2), 2)
            st.caption(f"Calculated BMI: **{bmi:.2f}**")
        else:
            bmi = st.slider("Body Mass Index (BMI)", min_value=15.0, max_value=55.0, step=0.1, key="input_bmi")

        c1, c2 = st.columns(2)
        with c1:
            gender = st.selectbox(
                "Gender",
                options=list(VALID_GENDERS),
                format_func=str.title,
                key="input_gender",
            )
            smoker = st.selectbox(
                "Smoker",
                options=list(VALID_SMOKERS),
                format_func=lambda s: "Yes (Smoker)" if s == "yes" else "No (Non-Smoker)",
                key="input_smoker",
            )
        with c2:
            children = st.number_input("Dependents / Children", min_value=0, max_value=10, step=1, key="input_children")
            region = st.selectbox(
                "Region",
                options=list(VALID_REGIONS),
                format_func=str.title,
                key="input_region",
            )

    customer_profile = {
        "Age": age,
        "Gender": gender,
        "BMI": bmi,
        "Children": children,
        "Smoker": smoker,
        "Region": region,
    }

    with right_col:
        st.subheader("💵 Overall Yearly Insurance")
        bmi_label, bmi_tone = classify_bmi(bmi)

        if model is None:
            st.error(
                "Model file (`insurance_model.pkl`) or dataset (`insurance.csv`) was not found "
                f"in `{WORKSPACE_DIR}`. Open the left sidebar to upload it."
            )
            return

        yearly_insurance = predict_single(model, customer_profile)
        monthly_insurance = yearly_insurance / 12.0
        risk_label, risk_tone = assess_risk_tier(yearly_insurance, smoker, bmi)

        dataset_avg = NOTEBOOK_DESCRIBE_STATS["Insurance_Charges"]["mean"]
        if st.session_state["df_cleaned"] is not None:
            dataset_avg = float(st.session_state["df_cleaned"][TARGET_COLUMN].mean())
        pct_vs_avg = ((yearly_insurance - dataset_avg) / dataset_avg) * 100.0
        avg_direction = "above" if pct_vs_avg >= 0 else "below"
        r2_val = evaluation["r2"] if evaluation is not None else NOTEBOOK_METRICS["r2"]

        st.markdown(
            f"""
            <div class="hero-card">
                <div class="hero-label">Overall Yearly Insurance</div>
                <div class="hero-value">${yearly_insurance:,.2f} <span style="font-size:1.1rem;font-weight:500;opacity:0.75;">/ year</span></div>
                <div class="hero-sub">
                    ≈ <strong>${monthly_insurance:,.2f} / month</strong> &nbsp;|&nbsp;
                    {abs(pct_vs_avg):.1f}% {avg_direction} dataset average (${dataset_avg:,.2f})
                </div>
                <span class="badge badge-{risk_tone}">{risk_label}</span>
                <span class="badge badge-{bmi_tone}">BMI: {bmi_label} ({bmi:.1f})</span>
                <span class="badge badge-{'danger' if smoker == 'yes' else 'success'}">
                    {'Smoker Surcharge' if smoker == 'yes' else 'Non-Smoker Rate'}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Overall Yearly Insurance", f"${yearly_insurance:,.2f}")
        m2.metric("Monthly Equivalent", f"${monthly_insurance:,.2f}")
        m3.metric("Model R² Score", f"{r2_val:.4f}")

        st.markdown("#### What-If Impact on Yearly Insurance")
        scenario_df = compute_what_if_scenarios(model, customer_profile)
        fig_whatif = px.bar(
            scenario_df,
            x="Predicted_Annual_USD",
            y="Scenario",
            orientation="h",
            text=scenario_df["Predicted_Annual_USD"].map(lambda v: f"${v:,.0f}"),
            color="Delta_vs_Current_USD",
            color_continuous_scale=["#10b981", "#64748b", "#ef4444"],
            color_continuous_midpoint=0,
        )
        fig_whatif.update_layout(
            height=260,
            margin=dict(l=10, r=25, t=10, b=10),
            xaxis_title="Yearly Insurance ($)",
            yaxis_title="",
            coloraxis_showscale=False,
            yaxis=dict(categoryorder="total ascending"),
        )
        fig_whatif.update_traces(textposition="outside")
        st.plotly_chart(fig_whatif, width="stretch")


def main() -> None:
    """Entry point for the InsurePredict AI single-page dashboard."""
    inject_custom_css()
    init_session_state()

    if not st.session_state["bootstrapped"]:
        sync_workspace_resources(force_retrain=False)
        st.session_state["bootstrapped"] = True

    render_optional_sidebar()
    render_single_page_calculator()


if __name__ == "__main__":
    main()
