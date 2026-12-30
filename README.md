# insurance-premium-claculator

**InsurePredict AI – Insurance Premium Calculator** is a Machine Learning based dashboard that predicts annual insurance premiums based on customer details (`Age`, `Gender`, `BMI`, `Children`, `Smoker`, `Region`) using a `ColumnTransformer` (`OneHotEncoder`) + `GradientBoostingRegressor` pipeline.

## Project Files

- `app.py` — Single-page Yearly Insurance Calculator UI (`Age`, `BMI`, `Gender`, `Children`, `Smoker`, `Region` → Overall Yearly Insurance + Monthly Equivalent + What-If comparison)
- `ml_pipeline.py` — Data cleaning, preprocessing, training, evaluation, and prediction helpers
- `InsurePredict_AI.ipynb` — Exploratory Data Analysis & model training notebook
- `dataset/insurance.csv` — Medical Cost Personal Dataset (1,338 raw rows / 1,337 deduplicated rows)
- `insurance_model.pkl` — Trained `GradientBoostingRegressor` pipeline
- `requirements.txt` — Python dependencies

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
