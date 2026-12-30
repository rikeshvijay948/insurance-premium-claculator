"""ML pipeline utilities for the InsurePredict AI dashboard.

Mirrors the preprocessing, EDA cleaning, and GradientBoostingRegressor pipeline
defined in InsurePredict_AI_(2).ipynb.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

CATEGORICAL_FEATURES: list[str] = ["Gender", "Smoker", "Region"]
NUMERICAL_FEATURES: list[str] = ["Age", "BMI", "Children"]
FEATURE_COLUMNS: list[str] = [*NUMERICAL_FEATURES, *CATEGORICAL_FEATURES]
MODEL_FEATURE_ORDER: list[str] = [
    "Age",
    "Gender",
    "BMI",
    "Children",
    "Smoker",
    "Region",
]
TARGET_COLUMN: str = "Insurance_Charges"

VALID_GENDERS: tuple[str, ...] = ("female", "male")
VALID_SMOKERS: tuple[str, ...] = ("no", "yes")
VALID_REGIONS: tuple[str, ...] = (
    "southwest",
    "southeast",
    "northwest",
    "northeast",
)

RAW_TO_CLEAN_COLUMNS: dict[str, str] = {
    "age": "Age",
    "sex": "Gender",
    "gender": "Gender",
    "bmi": "BMI",
    "children": "Children",
    "smoker": "Smoker",
    "region": "Region",
    "charges": "Insurance_Charges",
    "insurance_charges": "Insurance_Charges",
}

NOTEBOOK_METRICS: dict[str, float | int] = {
    "mae": 2542.19,
    "rmse": 4283.93,
    "r2": 0.9001,
    "train_records": 1069,
    "test_records": 268,
    "raw_rows": 1338,
    "clean_rows": 1337,
    "duplicates_removed": 1,
}

NOTEBOOK_FEATURE_IMPORTANCE: list[dict[str, float | str]] = [
    {"Feature": "categorical__Smoker_no", "Importance": 0.436775},
    {"Feature": "categorical__Smoker_yes", "Importance": 0.234319},
    {"Feature": "numerical__BMI", "Importance": 0.188089},
    {"Feature": "numerical__Age", "Importance": 0.122480},
    {"Feature": "numerical__Children", "Importance": 0.013737},
    {"Feature": "categorical__Region_northeast", "Importance": 0.001777},
    {"Feature": "categorical__Region_northwest", "Importance": 0.000851},
    {"Feature": "categorical__Region_southwest", "Importance": 0.000835},
    {"Feature": "categorical__Gender_male", "Importance": 0.000519},
    {"Feature": "categorical__Gender_female", "Importance": 0.000359},
    {"Feature": "categorical__Region_southeast", "Importance": 0.000258},
]

NOTEBOOK_REGION_CHARGES: dict[str, float] = {
    "southwest": 12346.94,
    "northwest": 12450.84,
    "northeast": 13406.38,
    "southeast": 14735.41,
}

NOTEBOOK_DESCRIBE_STATS: dict[str, dict[str, float]] = {
    "Age": {
        "count": 1337.0,
        "mean": 39.222139,
        "std": 14.044333,
        "min": 18.0,
        "25%": 27.0,
        "50%": 39.0,
        "75%": 51.0,
        "max": 64.0,
    },
    "BMI": {
        "count": 1337.0,
        "mean": 30.663452,
        "std": 6.100468,
        "min": 15.96,
        "25%": 26.29,
        "50%": 30.40,
        "75%": 34.70,
        "max": 53.13,
    },
    "Children": {
        "count": 1337.0,
        "mean": 1.095737,
        "std": 1.205571,
        "min": 0.0,
        "25%": 0.0,
        "50%": 1.0,
        "75%": 2.0,
        "max": 5.0,
    },
    "Insurance_Charges": {
        "count": 1337.0,
        "mean": 13279.121487,
        "std": 12110.359656,
        "min": 1121.8739,
        "25%": 4746.344,
        "50%": 9386.1613,
        "75%": 16657.71745,
        "max": 63770.42801,
    },
}

SAMPLE_CUSTOMER: dict[str, Any] = {
    "Age": 25,
    "Gender": "male",
    "BMI": 26.5,
    "Children": 0,
    "Smoker": "no",
    "Region": "southwest",
}


def discover_local_files(base_dir: Path) -> dict[str, Path | None]:
    """Locate model, CSV dataset, or archive zip in standard workspace locations."""
    search_dirs = [base_dir, base_dir / "dataset", base_dir / "data", base_dir / "models"]
    found: dict[str, Path | None] = {
        "model_path": None,
        "csv_path": None,
        "zip_path": None,
    }

    for folder in search_dirs:
        if not folder.exists():
            continue
        if found["model_path"] is None:
            candidate = folder / "insurance_model.pkl"
            if candidate.is_file():
                found["model_path"] = candidate
        if found["csv_path"] is None:
            candidate = folder / "insurance.csv"
            if candidate.is_file():
                found["csv_path"] = candidate
        if found["zip_path"] is None:
            candidate = folder / "archive.zip"
            if candidate.is_file():
                found["zip_path"] = candidate

    return found


def extract_csv_from_zip(
    zip_source: Path | bytes | io.BytesIO,
    target_dir: Path,
) -> Path:
    """Extract the first CSV (preferring insurance.csv) from a zip archive safely."""
    target_dir.mkdir(parents=True, exist_ok=True)
    stream: Any = io.BytesIO(zip_source) if isinstance(zip_source, bytes) else zip_source

    with zipfile.ZipFile(stream, "r") as zip_ref:
        csv_members = [
            name
            for name in zip_ref.namelist()
            if name.lower().endswith(".csv") and not name.startswith("__MACOSX")
        ]
        if not csv_members:
            raise ValueError("No CSV file was found inside the uploaded archive.")

        preferred = next(
            (name for name in csv_members if Path(name).name.lower() == "insurance.csv"),
            csv_members[0],
        )
        output_path = target_dir / "insurance.csv"
        with zip_ref.open(preferred) as src, output_path.open("wb") as dst:
            dst.write(src.read())
        return output_path


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map raw or mixed-case column names to the notebook's canonical column names."""
    rename_map: dict[str, str] = {}
    for col in df.columns:
        normalized = str(col).strip().lower()
        if normalized in RAW_TO_CLEAN_COLUMNS:
            rename_map[col] = RAW_TO_CLEAN_COLUMNS[normalized]
    return df.rename(columns=rename_map)


def clean_feature_dataframe(df: pd.DataFrame, require_target: bool = True) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply the notebook's duplicate removal, column renaming, and validation checks."""
    standardized = standardize_columns(df.copy())
    required = [*MODEL_FEATURE_ORDER, TARGET_COLUMN] if require_target else MODEL_FEATURE_ORDER
    missing = [col for col in required if col not in standardized.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    raw_rows = len(standardized)
    duplicate_count = int(standardized.duplicated().sum())
    cleaned = standardized.drop_duplicates().copy()

    for cat_col in CATEGORICAL_FEATURES:
        cleaned[cat_col] = cleaned[cat_col].astype(str).str.strip().str.lower()

    for num_col in NUMERICAL_FEATURES:
        cleaned[num_col] = pd.to_numeric(cleaned[num_col], errors="coerce")
        if cleaned[num_col].isna().any():
            cleaned[num_col] = cleaned[num_col].fillna(cleaned[num_col].median())

    if require_target:
        cleaned[TARGET_COLUMN] = pd.to_numeric(cleaned[TARGET_COLUMN], errors="coerce")
        cleaned = cleaned.dropna(subset=[TARGET_COLUMN])
        cleaned = cleaned[cleaned[TARGET_COLUMN] > 0]

    cleaned = cleaned[(cleaned["Age"] > 0) & (cleaned["BMI"] > 0) & (cleaned["Children"] >= 0)]
    cleaned = cleaned.reset_index(drop=True)

    report = {
        "raw_rows": raw_rows,
        "duplicates_removed": duplicate_count,
        "clean_rows": len(cleaned),
        "invalid_removed": max(0, (raw_rows - duplicate_count) - len(cleaned)),
    }
    return cleaned, report


def load_and_clean_dataset(csv_source: Path | str | io.BytesIO | bytes) -> tuple[pd.DataFrame, dict[str, int]]:
    """Read a CSV source and return the cleaned DataFrame plus cleaning metrics."""
    source: Any = io.BytesIO(csv_source) if isinstance(csv_source, bytes) else csv_source
    raw_df = pd.read_csv(source)
    return clean_feature_dataframe(raw_df, require_target=True)


def build_training_pipeline() -> Pipeline:
    """Create the exact ColumnTransformer + GradientBoostingRegressor pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
            (
                "numerical",
                "passthrough",
                NUMERICAL_FEATURES,
            ),
        ]
    )
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "regressor",
                GradientBoostingRegressor(
                    n_estimators=100,
                    learning_rate=0.1,
                    max_depth=3,
                    random_state=42,
                ),
            ),
        ]
    )


def extract_feature_importance(model: Pipeline) -> pd.DataFrame:
    """Extract sorted feature importances from a fitted pipeline."""
    steps = getattr(model, "named_steps", None)
    if isinstance(steps, dict) and "preprocessor" in steps and "regressor" in steps:
        preprocessor = steps["preprocessor"]
        regressor = steps["regressor"]
        if hasattr(regressor, "feature_importances_"):
            encoded_features = preprocessor.get_feature_names_out()
            importances = regressor.feature_importances_
            return (
                pd.DataFrame({"Feature": encoded_features, "Importance": importances})
                .sort_values(by="Importance", ascending=False)
                .reset_index(drop=True)
            )
    return pd.DataFrame(NOTEBOOK_FEATURE_IMPORTANCE)


def evaluate_model_on_split(model: Pipeline, df_cleaned: pd.DataFrame) -> dict[str, Any]:
    """Evaluate a fitted pipeline using the notebook's 80/20 split (random_state=42)."""
    X = df_cleaned[MODEL_FEATURE_ORDER]
    y = df_cleaned[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    y_pred = model.predict(X_test)
    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred))

    eval_df = X_test.copy()
    eval_df["Actual_Charges"] = y_test.values
    eval_df["Predicted_Charges"] = y_pred
    eval_df["Residual"] = eval_df["Actual_Charges"] - eval_df["Predicted_Charges"]

    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4),
        "train_records": len(X_train),
        "test_records": len(X_test),
        "eval_df": eval_df.reset_index(drop=True),
        "feature_importance": extract_feature_importance(model),
    }


def train_and_evaluate(
    df_cleaned: pd.DataFrame,
    save_path: Path | None = None,
) -> tuple[Pipeline, dict[str, Any]]:
    """Train the GradientBoostingRegressor pipeline, evaluate it, and optionally save."""
    X = df_cleaned[MODEL_FEATURE_ORDER]
    y = df_cleaned[TARGET_COLUMN]
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)

    model = build_training_pipeline()
    model.fit(X_train, y_train)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, save_path)

    evaluation = evaluate_model_on_split(model, df_cleaned)
    return model, evaluation


def load_model(model_source: Path | str | bytes | io.BytesIO) -> Pipeline:
    """Load a serialized scikit-learn pipeline from disk or memory."""
    source: Any = io.BytesIO(model_source) if isinstance(model_source, bytes) else model_source
    loaded = joblib.load(source)
    if not hasattr(loaded, "predict"):
        raise ValueError("Loaded pickle file does not expose a .predict() method.")
    return loaded


def validate_customer_input(customer: dict[str, Any]) -> pd.DataFrame:
    """Validate and normalize a single customer profile into a model-ready DataFrame."""
    age = int(customer["Age"])
    bmi = float(customer["BMI"])
    children = int(customer["Children"])
    gender = str(customer["Gender"]).strip().lower()
    smoker = str(customer["Smoker"]).strip().lower()
    region = str(customer["Region"]).strip().lower()

    if age <= 0 or age > 120:
        raise ValueError("Age must be between 1 and 120.")
    if bmi <= 0 or bmi > 100:
        raise ValueError("BMI must be between 0.1 and 100.")
    if children < 0 or children > 20:
        raise ValueError("Children must be between 0 and 20.")
    if gender not in VALID_GENDERS:
        raise ValueError(f"Gender must be one of {VALID_GENDERS}.")
    if smoker not in VALID_SMOKERS:
        raise ValueError(f"Smoker must be one of {VALID_SMOKERS}.")
    if region not in VALID_REGIONS:
        raise ValueError(f"Region must be one of {VALID_REGIONS}.")

    return pd.DataFrame(
        [
            {
                "Age": age,
                "Gender": gender,
                "BMI": round(bmi, 2),
                "Children": children,
                "Smoker": smoker,
                "Region": region,
            }
        ],
        columns=MODEL_FEATURE_ORDER,
    )


def predict_single(model: Pipeline, customer: dict[str, Any]) -> float:
    """Predict annual insurance charges for one customer profile."""
    row_df = validate_customer_input(customer)
    prediction = float(model.predict(row_df)[0])
    return round(max(0.0, prediction), 2)


def predict_batch(model: Pipeline, raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean feature columns on a batch DataFrame and append predicted charges."""
    cleaned_features, _ = clean_feature_dataframe(raw_df, require_target=False)
    preds = model.predict(cleaned_features[MODEL_FEATURE_ORDER])
    result = cleaned_features.copy()
    result["Predicted_Insurance_Charges"] = np.round(np.maximum(0.0, preds), 2)
    return result


def classify_bmi(bmi: float) -> tuple[str, str]:
    """Return a clinical BMI category and status token."""
    if bmi < 18.5:
        return "Underweight", "info"
    if bmi < 25.0:
        return "Normal Weight", "success"
    if bmi < 30.0:
        return "Overweight", "warning"
    return "Obese", "danger"


def assess_risk_tier(predicted_charge: float, smoker: str, bmi: float) -> tuple[str, str]:
    """Classify the estimated premium into an intuitive underwriting risk tier."""
    if predicted_charge >= 25000 or (smoker == "yes" and bmi >= 30):
        return "High Risk Tier", "danger"
    if predicted_charge >= 12000 or smoker == "yes" or bmi >= 30:
        return "Elevated Risk Tier", "warning"
    if predicted_charge >= 6000:
        return "Moderate Risk Tier", "info"
    return "Low Risk Tier", "success"


def compute_what_if_scenarios(model: Pipeline, customer: dict[str, Any]) -> pd.DataFrame:
    """Compute live what-if scenarios showing how individual factors shift the premium."""
    base_pred = predict_single(model, customer)
    scenarios: list[tuple[str, dict[str, Any]]] = [
        ("Current Profile", dict(customer)),
        (
            "Switch Smoking Status"
            if customer["Smoker"] == "no"
            else "Quit Smoking (Smoker = No)",
            {**customer, "Smoker": "yes" if customer["Smoker"] == "no" else "no"},
        ),
        ("Target Healthy BMI (22.5)", {**customer, "BMI": 22.5}),
        ("Age +10 Years", {**customer, "Age": min(100, int(customer["Age"]) + 10)}),
        ("Obese BMI Threshold (32.0)", {**customer, "BMI": 32.0}),
    ]

    rows = []
    for label, profile in scenarios:
        pred = predict_single(model, profile)
        delta = round(pred - base_pred, 2)
        rows.append(
            {
                "Scenario": label,
                "Predicted_Annual_USD": pred,
                "Monthly_USD": round(pred / 12.0, 2),
                "Delta_vs_Current_USD": delta,
            }
        )

    return pd.DataFrame(rows)


def compute_region_comparison(model: Pipeline, customer: dict[str, Any]) -> pd.DataFrame:
    """Predict how the exact same customer profile prices across all four regions."""
    rows = []
    for region in VALID_REGIONS:
        pred = predict_single(model, {**customer, "Region": region})
        rows.append(
            {
                "Region": region.title(),
                "Is_Selected": region == customer["Region"],
                "Predicted_Annual_USD": pred,
            }
        )
    return pd.DataFrame(rows).sort_values("Predicted_Annual_USD").reset_index(drop=True)
