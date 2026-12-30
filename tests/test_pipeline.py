"""Unit tests for the InsurePredict AI ML pipeline."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_pipeline import (
    SAMPLE_CUSTOMER,
    assess_risk_tier,
    classify_bmi,
    clean_feature_dataframe,
    compute_region_comparison,
    compute_what_if_scenarios,
    discover_local_files,
    extract_csv_from_zip,
    load_and_clean_dataset,
    load_model,
    predict_batch,
    predict_single,
    train_and_evaluate,
)


def _make_synthetic_insurance_df(n_rows: int = 80) -> pd.DataFrame:
    """Create a realistic synthetic dataset matching insurance.csv schema for unit tests."""
    rng = np.random.default_rng(42)
    ages = rng.integers(18, 65, size=n_rows)
    sexes = rng.choice(["male", "female"], size=n_rows)
    bmis = np.round(rng.uniform(18.0, 42.0, size=n_rows), 2)
    children = rng.integers(0, 5, size=n_rows)
    smokers = rng.choice(["yes", "no"], size=n_rows, p=[0.25, 0.75])
    regions = rng.choice(["southwest", "southeast", "northwest", "northeast"], size=n_rows)
    charges = (
        2500
        + ages * 220
        + bmis * 180
        + children * 450
        + np.where(smokers == "yes", 21000, 0)
        + rng.normal(0, 300, size=n_rows)
    )
    return pd.DataFrame(
        {
            "age": ages,
            "sex": sexes,
            "bmi": bmis,
            "children": children,
            "smoker": smokers,
            "region": regions,
            "charges": np.round(np.maximum(1000.0, charges), 2),
        }
    )


def test_clean_feature_dataframe_standardizes_and_deduplicates() -> None:
    df = _make_synthetic_insurance_df(10)
    df.loc[0, "sex"] = "  Male "
    df.loc[0, "smoker"] = " NO "
    df.loc[0, "region"] = " SouthWest "
    df_with_dup = pd.concat([df, df.iloc[[1]]], ignore_index=True)

    cleaned, report = clean_feature_dataframe(df_with_dup, require_target=True)

    assert report["raw_rows"] == 11
    assert report["duplicates_removed"] == 1
    assert report["clean_rows"] == 10
    assert list(cleaned.columns) == [
        "Age",
        "Gender",
        "BMI",
        "Children",
        "Smoker",
        "Region",
        "Insurance_Charges",
    ]
    assert cleaned.loc[0, "Gender"] == "male"
    assert cleaned.loc[0, "Smoker"] == "no"
    assert cleaned.loc[0, "Region"] == "southwest"


def test_extract_csv_from_zip_and_discover(tmp_path: Path) -> None:
    df = _make_synthetic_insurance_df(12)
    zip_path = tmp_path / "archive.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("nested/insurance.csv", df.to_csv(index=False))

    extracted = extract_csv_from_zip(zip_path, tmp_path / "dataset")
    assert extracted.is_file()

    discovered = discover_local_files(tmp_path)
    assert discovered["csv_path"] == extracted
    assert discovered["zip_path"] == zip_path
    assert discovered["model_path"] is None

    loaded_df, report = load_and_clean_dataset(extracted)
    assert report["clean_rows"] == 12
    assert len(loaded_df) == 12


def test_train_save_load_and_predict(tmp_path: Path) -> None:
    raw_df = _make_synthetic_insurance_df(100)
    cleaned_df, _ = clean_feature_dataframe(raw_df, require_target=True)
    model_path = tmp_path / "insurance_model.pkl"

    model, evaluation = train_and_evaluate(cleaned_df, save_path=model_path)
    assert model_path.is_file()
    assert evaluation["r2"] > 0.8
    assert evaluation["mae"] >= 0
    assert evaluation["rmse"] >= evaluation["mae"]
    assert not evaluation["feature_importance"].empty

    reloaded = load_model(model_path)
    non_smoker_pred = predict_single(reloaded, SAMPLE_CUSTOMER)
    smoker_pred = predict_single(reloaded, {**SAMPLE_CUSTOMER, "Smoker": "yes"})
    assert smoker_pred > non_smoker_pred + 10000

    what_if_df = compute_what_if_scenarios(reloaded, SAMPLE_CUSTOMER)
    assert len(what_if_df) == 5
    assert "Predicted_Annual_USD" in what_if_df.columns

    region_df = compute_region_comparison(reloaded, SAMPLE_CUSTOMER)
    assert len(region_df) == 4
    assert region_df["Is_Selected"].sum() == 1

    batch_input = raw_df.drop(columns=["charges"]).head(5)
    batch_out = predict_batch(reloaded, batch_input)
    assert len(batch_out) == 5
    assert "Predicted_Insurance_Charges" in batch_out.columns


def test_validation_and_risk_helpers() -> None:
    raw_df = _make_synthetic_insurance_df(30)
    cleaned_df, _ = clean_feature_dataframe(raw_df, require_target=True)
    model, _ = train_and_evaluate(cleaned_df)

    with pytest.raises(ValueError):
        predict_single(model, {**SAMPLE_CUSTOMER, "Age": -1})

    with pytest.raises(ValueError):
        predict_single(model, {**SAMPLE_CUSTOMER, "Region": "mars"})

    assert classify_bmi(17.5)[0] == "Underweight"
    assert classify_bmi(22.0)[0] == "Normal Weight"
    assert classify_bmi(27.0)[0] == "Overweight"
    assert classify_bmi(33.0)[0] == "Obese"
    assert assess_risk_tier(30000.0, "yes", 32.0)[0] == "High Risk Tier"
    assert assess_risk_tier(3300.0, "no", 24.0)[0] == "Low Risk Tier"
