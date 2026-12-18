import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

st.set_page_config(page_title="Weather ML Workbench", layout="wide")
st.title("Weather Data ML Pipeline: Preprocessing, Modeling & Evaluation")
st.caption("Single-page interactive UI built on raw data.csv (146,304 hourly records)")


@st.cache_data
def load_raw_data(path: str = "raw data.csv") -> pd.DataFrame:
    # Skip the 3 metadata/blank lines at the top of the Open-Meteo CSV
    return pd.read_csv(path, skiprows=3)


def preprocess_and_engineer(
    df: pd.DataFrame, handle_outliers: bool = True, iqr_factor: float = 1.5
) -> pd.DataFrame:
    data = df.copy()
    data.columns = [c.strip() for c in data.columns]

    # 1. Data cleaning: parse datetime, drop duplicates, impute any missing values
    data["time"] = pd.to_datetime(data["time"], errors="coerce")
    data = data.dropna(subset=["time"]).drop_duplicates()

    num_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    for col in num_cols:
        if data[col].isna().any():
            data[col] = data[col].fillna(data[col].median())

    # 2. Feature engineering: time & domain features
    data["hour"] = data["time"].dt.hour
    data["month"] = data["time"].dt.month
    data["dayofweek"] = data["time"].dt.dayofweek
    data["hour_sin"] = np.sin(2 * np.pi * data["hour"] / 24)
    data["hour_cos"] = np.cos(2 * np.pi * data["hour"] / 24)
    data["month_sin"] = np.sin(2 * np.pi * data["month"] / 12)
    data["month_cos"] = np.cos(2 * np.pi * data["month"] / 12)
    data["temp_soil_diff"] = (
        data["temperature_2m (°C)"] - data["soil_temperature_7_to_28cm (°C)"]
    )
    data["is_raining"] = (data["rain (mm)"] > 0).astype(int)

    # 3. Noise / outlier handling (IQR capping on selected continuous predictors)
    if handle_outliers:
        cap_cols = [
            "wind_speed_10m (km/h)",
            "pressure_msl (hPa)",
            "vapour_pressure_deficit (kPa)",
        ]
        for col in cap_cols:
            if col in data.columns:
                q1, q3 = data[col].quantile([0.25, 0.75])
                iqr = q3 - q1
                low, high = q1 - iqr_factor * iqr, q3 + iqr_factor * iqr
                data[col] = data[col].clip(low, high)

    return data


# Load data
try:
    raw_df = load_raw_data("raw data.csv")
except FileNotFoundError:
    uploaded = st.file_uploader("Upload raw data.csv", type=["csv"])
    if not uploaded:
        st.stop()
    raw_df = pd.read_csv(uploaded, skiprows=3)

# Sidebar controls
st.sidebar.header("Pipeline Controls")
task_type = st.sidebar.radio(
    "Problem Type", ["Regression (Temperature)", "Classification (Rain Yes/No)"]
)
sample_size = st.sidebar.slider(
    "Sample Size (for fast training)", 2000, 30000, 10000, step=2000
)
handle_outliers = st.sidebar.checkbox("Apply IQR Outlier Capping", value=True)
test_size = st.sidebar.slider("Test Split Ratio", 0.1, 0.4, 0.2, step=0.05)

if task_type.startswith("Regression"):
    available_models = [
        "Linear Regression",
        "Decision Tree",
        "Random Forest",
        "KNN",
        "Artificial Neural Network",
    ]
else:
    available_models = [
        "Decision Tree",
        "Random Forest",
        "KNN",
        "Artificial Neural Network",
    ]

selected_models = st.sidebar.multiselect(
    "Select ML Algorithms", available_models, default=available_models
)

# Preprocess data
df = preprocess_and_engineer(raw_df, handle_outliers=handle_outliers)

# --- SECTION 2: DATA PREPROCESSING & FEATURE ENGINEERING ---
st.header("2. Data Preprocessing & Feature Engineering")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", f"{len(df):,}")
c2.metric("Missing Values (Raw)", f"{raw_df.isna().sum().sum()}")
c3.metric("Duplicates (Raw)", f"{raw_df.duplicated().sum()}")
c4.metric("Rain Events (>0 mm)", f"{df['is_raining'].sum():,} ({df['is_raining'].mean()*100:.1f}%)")

with st.expander("Preview Cleaned & Engineered Dataset", expanded=False):
    st.dataframe(df.head(15), use_container_width=True)

col_dist, col_corr = st.columns(2)
with col_dist:
    st.subheader("Distribution Analysis")
    dist_col = st.selectbox(
        "Select Feature to Inspect",
        [
            "temperature_2m (°C)",
            "relative_humidity_2m (%)",
            "wind_speed_10m (km/h)",
            "pressure_msl (hPa)",
            "vapour_pressure_deficit (kPa)",
            "soil_temperature_7_to_28cm (°C)",
            "soil_moisture_100_to_255cm (m³/m³)",
            "temp_soil_diff",
        ],
    )
    fig, ax = plt.subplots(figsize=(6, 3.8))
    sns.histplot(df[dist_col], bins=40, kde=True, ax=ax, color="#2563eb")
    ax.set_title(f"Distribution of {dist_col}")
    st.pyplot(fig)
    plt.close(fig)

with col_corr:
    st.subheader("Correlation Heatmap (Feature Selection)")
    corr_cols = [
        "temperature_2m (°C)",
        "relative_humidity_2m (%)",
        "rain (mm)",
        "wind_speed_10m (km/h)",
        "pressure_msl (hPa)",
        "vapour_pressure_deficit (kPa)",
        "soil_temperature_7_to_28cm (°C)",
        "soil_moisture_100_to_255cm (m³/m³)",
        "temp_soil_diff",
    ]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    sns.heatmap(df[corr_cols].corr(), cmap="coolwarm", center=0, fmt=".2f", annot=True, ax=ax, annot_kws={"size": 7})
    ax.set_title("Feature Correlation Matrix")
    st.pyplot(fig)
    plt.close(fig)

# --- SECTION 3 & 4: MODEL BUILDING & EVALUATION ---
st.header("3. Model Building & 4. Model Evaluation")

# Feature set selection (avoiding target leakage)
if task_type.startswith("Regression"):
    target_col = "temperature_2m (°C)"
    feature_cols = [
        "relative_humidity_2m (%)",
        "rain (mm)",
        "wind_speed_10m (km/h)",
        "pressure_msl (hPa)",
        "vapour_pressure_deficit (kPa)",
        "soil_temperature_7_to_28cm (°C)",
        "soil_moisture_100_to_255cm (m³/m³)",
        "snowfall (cm)",
        "hour_sin",
        "hour_cos",
        "month_sin",
        "month_cos",
    ]
else:
    target_col = "is_raining"
    feature_cols = [
        "temperature_2m (°C)",
        "relative_humidity_2m (%)",
        "wind_speed_10m (km/h)",
        "pressure_msl (hPa)",
        "vapour_pressure_deficit (kPa)",
        "soil_temperature_7_to_28cm (°C)",
        "soil_moisture_100_to_255cm (m³/m³)",
        "hour_sin",
        "hour_cos",
        "month_sin",
        "month_cos",
        "temp_soil_diff",
    ]

if st.button("Train & Evaluate Selected Models", type="primary"):
    if not selected_models:
        st.warning("Please select at least one model in the sidebar.")
        st.stop()

    sampled = df.sample(n=min(sample_size, len(df)), random_state=42)
    X = sampled[feature_cols]
    y = sampled[target_col]

    stratify = y if task_type.startswith("Classification") else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=stratify
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    results = []
    predictions = {}

    progress = st.progress(0)
    for idx, name in enumerate(selected_models):
        if task_type.startswith("Regression"):
            models = {
                "Linear Regression": LinearRegression(),
                "Decision Tree": DecisionTreeRegressor(max_depth=10, random_state=42),
                "Random Forest": RandomForestRegressor(n_estimators=50, max_depth=12, n_jobs=-1, random_state=42),
                "KNN": KNeighborsRegressor(n_neighbors=7, n_jobs=-1),
                "Artificial Neural Network": MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=150, random_state=42),
            }
            model = models[name]
            use_scaled = name in ["Linear Regression", "KNN", "Artificial Neural Network"]
            model.fit(X_train_sc if use_scaled else X_train, y_train)
            y_pred = model.predict(X_test_sc if use_scaled else X_test)

            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            r2 = r2_score(y_test, y_pred)
            results.append({"Model": name, "MAE": mae, "RMSE": rmse, "R2": r2})
            predictions[name] = y_pred
        else:
            models = {
                "Decision Tree": DecisionTreeClassifier(max_depth=10, random_state=42),
                "Random Forest": RandomForestClassifier(n_estimators=50, max_depth=12, n_jobs=-1, random_state=42),
                "KNN": KNeighborsClassifier(n_neighbors=7, n_jobs=-1),
                "Artificial Neural Network": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=150, random_state=42),
            }
            model = models[name]
            use_scaled = name in ["KNN", "Artificial Neural Network"]
            model.fit(X_train_sc if use_scaled else X_train, y_train)
            y_pred = model.predict(X_test_sc if use_scaled else X_test)

            results.append({
                "Model": name,
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred, zero_division=0),
                "Recall": recall_score(y_test, y_pred, zero_division=0),
                "F1-Score": f1_score(y_test, y_pred, zero_division=0),
            })
            predictions[name] = y_pred

        progress.progress((idx + 1) / len(selected_models))

    res_df = pd.DataFrame(results)
    st.subheader("Model Comparison Table")
    st.dataframe(res_df.style.format(precision=4), use_container_width=True)

    # Visualizations
    v1, v2 = st.columns(2)
    if task_type.startswith("Regression"):
        with v1:
            fig, ax = plt.subplots(figsize=(6, 4))
            res_melted = res_df.melt(id_vars="Model", value_vars=["MAE", "RMSE"])
            sns.barplot(data=res_melted, x="Model", y="value", hue="variable", ax=ax)
            ax.set_title("Error Metrics Comparison (Lower is Better)")
            ax.set_ylabel("Error (°C)")
            plt.xticks(rotation=20, ha="right")
            st.pyplot(fig)
            plt.close(fig)

        with v2:
            best_name = res_df.sort_values("R2", ascending=False).iloc[0]["Model"]
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.scatter(y_test, predictions[best_name], alpha=0.25, s=10, color="#059669")
            lims = [min(y_test.min(), predictions[best_name].min()), max(y_test.max(), predictions[best_name].max())]
            ax.plot(lims, lims, "r--", lw=1.5)
            ax.set_xlabel("Actual Temperature (°C)")
            ax.set_ylabel("Predicted Temperature (°C)")
            ax.set_title(f"Actual vs Predicted — {best_name}")
            st.pyplot(fig)
            plt.close(fig)
    else:
        with v1:
            fig, ax = plt.subplots(figsize=(6, 4))
            res_melted = res_df.melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1-Score"])
            sns.barplot(data=res_melted, x="Model", y="value", hue="variable", ax=ax)
            ax.set_title("Classification Metrics Comparison (Higher is Better)")
            ax.set_ylim(0, 1.05)
            plt.xticks(rotation=20, ha="right")
            st.pyplot(fig)
            plt.close(fig)

        with v2:
            best_name = res_df.sort_values("F1-Score", ascending=False).iloc[0]["Model"]
            cm = confusion_matrix(y_test, predictions[best_name])
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.heatmap(
                cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Rain", "Rain"],
                yticklabels=["No Rain", "Rain"],
                ax=ax,
            )
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_title(f"Confusion Matrix — {best_name}")
            st.pyplot(fig)
            plt.close(fig)