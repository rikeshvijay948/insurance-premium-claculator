"""Streamlit AppTest integration tests for single-page app.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _make_sample_df(n_rows: int = 120) -> pd.DataFrame:
    """Create a synthetic DataFrame matching insurance.csv schema for app tests."""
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


def test_app_renders_error_when_no_model_or_data(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("INSUREPREDICT_WORKSPACE", str(tmp_path))
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()

    assert not at.exception
    assert len(at.title) == 1
    assert "Yearly Insurance Calculator" in at.title[0].value
    assert len(at.error) >= 1


def test_app_works_out_of_the_box_with_workspace_model() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    assert not at.exception
    assert not at.error
    metric_map = {m.label: m.value for m in at.metric}
    assert "Overall Yearly Insurance" in metric_map
    assert metric_map["Overall Yearly Insurance"] == "$3,333.88"
    assert "Monthly Equivalent" in metric_map
    assert "Model R² Score" in metric_map

    smoker_select = next(sb for sb in at.selectbox if sb.label == "Smoker")
    smoker_select.set_value("yes").run()

    assert not at.exception
    updated_val = float(
        next(m.value for m in at.metric if m.label == "Overall Yearly Insurance")
        .replace("$", "")
        .replace(",", "")
    )
    assert updated_val > 15000.0


def test_app_trains_and_predicts_from_csv_in_clean_dir(tmp_path: Path, monkeypatch) -> None:
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    df = _make_sample_df(120)
    (dataset_dir / "insurance.csv").write_text(df.to_csv(index=False), encoding="utf-8")

    monkeypatch.setenv("INSUREPREDICT_WORKSPACE", str(tmp_path))
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    assert not at.exception
    assert not at.error
    assert (tmp_path / "insurance_model.pkl").is_file()
    metric_labels = [m.label for m in at.metric]
    assert "Overall Yearly Insurance" in metric_labels
