from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split


st.set_page_config(
    page_title="Crop Yield Estimator",
    page_icon="🌾",
    layout="wide",
)

DATA_FILE = Path(__file__).with_name("crop_yield.csv")
FEATURES = [
    "rainfall_mm",
    "fertilizer_kg",
    "temperature_c",
    "irrigation",
    "soil_type_Clay",
    "soil_type_Loamy",
    "soil_type_Sandy",
]


@st.cache_data
def load_data(path: str, modified: float) -> pd.DataFrame:
    data = pd.read_csv(path)
    required = {
        "rainfall_mm",
        "fertilizer_kg",
        "temperature_c",
        "soil_type",
        "irrigation",
        "yield_quintal",
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError("The CSV is missing these columns: " + ", ".join(sorted(missing)))

    data = data.drop_duplicates().copy()
    data["rainfall_mm"] = pd.to_numeric(
        data["rainfall_mm"].astype(str).str.replace("mm", "", regex=False).str.strip(),
        errors="coerce",
    )
    for column in ["fertilizer_kg", "temperature_c", "yield_quintal"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    # Match the notebook's correction for Fahrenheit values above 50.
    fahrenheit_rows = data["temperature_c"] > 50
    data.loc[fahrenheit_rows, "temperature_c"] = (
        data.loc[fahrenheit_rows, "temperature_c"] - 32
    ) * 5 / 9
    data["temperature_c"] = data["temperature_c"].round(1)
    data["fertilizer_kg"] = data["fertilizer_kg"].fillna(data["fertilizer_kg"].median())
    data["soil_type"] = (
        data["soil_type"].astype(str).str.strip().str.capitalize()
        .str.replace("soil", "", regex=False).str.strip()
        .replace({"Loam": "Loamy"})
    )
    data["irrigation"] = (
        data["irrigation"].astype(str).str.strip().str.capitalize()
        .replace({"Y": "Yes", "N": "No"})
    )
    data = data.dropna(subset=["rainfall_mm", "temperature_c", "yield_quintal"])
    data = data[data["soil_type"].isin(["Clay", "Loamy", "Sandy"])]
    data = data[data["irrigation"].isin(["Yes", "No"])]
    if len(data) < 5:
        raise ValueError("At least five valid rows are needed to train the model.")
    return data


@st.cache_resource
def train_model(path: str, modified: float):
    data = load_data(path, modified)
    x = pd.DataFrame(
        {
            "rainfall_mm": data["rainfall_mm"],
            "fertilizer_kg": data["fertilizer_kg"],
            "temperature_c": data["temperature_c"],
            "irrigation": data["irrigation"].map({"No": 0, "Yes": 1}),
        },
        index=data.index,
    )
    soil_dummies = pd.get_dummies(data["soil_type"], prefix="soil_type", dtype=int)
    x = pd.concat([x, soil_dummies], axis=1).reindex(columns=FEATURES, fill_value=0)
    y = data["yield_quintal"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )

    evaluation_model = GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42
    )
    evaluation_model.fit(x_train, y_train)
    test_predictions = evaluation_model.predict(x_test)
    metrics = {
        "r2": r2_score(y_test, test_predictions),
        "mae": mean_absolute_error(y_test, test_predictions),
        "rmse": root_mean_squared_error(y_test, test_predictions),
    }

    # Refit on all available cleaned rows for the farm estimate.
    model = GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42
    )
    model.fit(x, y)
    return data, model, metrics


st.title("🌾 Crop Yield Estimator")
st.write(
    "Estimate crop yield per acre from rainfall, fertilizer, temperature, soil type, "
    "and irrigation. The model is trained from the accompanying crop dataset."
)

if not DATA_FILE.exists():
    st.error("Could not find crop_yield.csv. Keep it in the same folder as app.py.")
    st.stop()

try:
    dataset, model, metrics = train_model(str(DATA_FILE), DATA_FILE.stat().st_mtime)
except Exception as error:
    st.error(f"Could not prepare the dataset: {error}")
    st.stop()

with st.sidebar:
    st.header("Farm conditions")
    rainfall = st.number_input(
        "Rainfall (mm)", min_value=0.0, max_value=5000.0, value=650.0, step=10.0
    )
    fertilizer = st.number_input(
        "Fertilizer (kg)", min_value=0.0, max_value=2000.0, value=120.0, step=5.0
    )
    temperature = st.number_input(
        "Temperature (°C)", min_value=-10.0, max_value=60.0, value=29.0, step=0.5
    )
    soil = st.selectbox("Soil type", ["Clay", "Loamy", "Sandy"])
    irrigation = st.selectbox("Irrigation", ["Yes", "No"])
    predict = st.button("Estimate yield", type="primary", use_container_width=True)

col_a, col_b, col_c = st.columns(3)
col_a.metric("Usable dataset rows", f"{len(dataset):,}")
col_b.metric("Test R²", f"{metrics['r2']:.3f}")
col_c.metric("Test mean absolute error", f"{metrics['mae']:.2f} quintals")

st.subheader("Yield estimate")
st.caption("Enter the farm conditions in the sidebar, then select Estimate yield.")
if predict:
    row = {name: 0 for name in FEATURES}
    row.update(
        {
            "rainfall_mm": rainfall,
            "fertilizer_kg": fertilizer,
            "temperature_c": temperature,
            "irrigation": 1 if irrigation == "Yes" else 0,
            f"soil_type_{soil}": 1,
        }
    )
    estimate = float(model.predict(pd.DataFrame([row], columns=FEATURES))[0])
    st.success(f"Estimated yield: **{estimate:.1f} quintals per acre**")
    st.caption("This is a model estimate based on patterns in the supplied dataset.")
else:
    st.info("Your estimate will appear here.")

with st.expander("About this model"):
    st.write(
        "This app follows the notebook's Gradient Boosting Regressor settings "
        "(200 estimators, learning rate 0.05, maximum depth 3). The notebook does "
        "not contain a voting ensemble. Test RMSE: "
        f"{metrics['rmse']:.2f} quintals."
    )
    st.write("The app removes duplicate rows and applies the notebook's data cleaning steps.")
