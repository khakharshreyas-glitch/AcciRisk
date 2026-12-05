#!/usr/bin/env python
# coding: utf-8

# =========================================================
# CELL 1: Import Required Libraries and Basic Setup
# =========================================================

import gc
import json
import os
import warnings

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.utils.class_weight import compute_class_weight

warnings.filterwarnings("default")

RANDOM_STATE = 42
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))


def display(obj):
    """Simple helper so notebook display() calls print cleanly in Python."""
    print(obj)


print("All libraries imported successfully!")
print("Pandas version:", pd.__version__)
print("Scikit-learn version:", sklearn.__version__)


# =========================================================
# CELL 2: Load US Accidents Dataset
# =========================================================

DATA_PATH = os.path.join(PROJECT_DIR, "dataset", "US_Accidents_March23_sampled_500k.csv")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError("Dataset not found. Check DATA_PATH: " + DATA_PATH)

required_columns = [
    "Severity",
    "Start_Time",
    "Start_Lat",
    "Start_Lng",
    "Temperature(F)",
    "Humidity(%)",
    "Pressure(in)",
    "Visibility(mi)",
    "Wind_Direction",
    "Wind_Speed(mph)",
    "Precipitation(in)",
    "Weather_Condition",
    "Sunrise_Sunset",
    "Civil_Twilight",
    "Nautical_Twilight",
    "Astronomical_Twilight",
    "State",
    "Amenity",
    "Bump",
    "Crossing",
    "Give_Way",
    "Junction",
    "No_Exit",
    "Railway",
    "Roundabout",
    "Station",
    "Stop",
    "Traffic_Calming",
    "Traffic_Signal",
    "Turning_Loop",
]

dtype_dict = {
    "Severity": "int8",
    "Start_Lat": "float32",
    "Start_Lng": "float32",
    "Temperature(F)": "float32",
    "Humidity(%)": "float32",
    "Pressure(in)": "float32",
    "Visibility(mi)": "float32",
    "Wind_Speed(mph)": "float32",
    "Precipitation(in)": "float32",
}

print("Loading complete dataset...")

df = pd.read_csv(
    DATA_PATH,
    usecols=required_columns,
    dtype=dtype_dict,
    low_memory=False,
)

print("\nDataset loaded successfully!")
print("Total rows:", df.shape[0])
print("Total columns:", df.shape[1])

print("\nMemory usage (MB):")
print(round(df.memory_usage(deep=True).sum() / (1024 ** 2), 2))

print("\nSeverity distribution:")
print(df["Severity"].value_counts().sort_index())

print("\nFirst 5 rows:")
display(df.head())


# =========================================================
# CELL 3: Dataset Quality Analysis
# =========================================================

print("=" * 50)
print("DATASET QUALITY REPORT")
print("=" * 50)

# 1. Missing values
missing_count = df.isnull().sum()
missing_percent = (missing_count / len(df) * 100).round(2)

missing_report = pd.DataFrame({
    "Missing Count": missing_count,
    "Missing %": missing_percent,
}).sort_values("Missing %", ascending=False)

print("\n1. MISSING VALUES")
display(missing_report)

# 2. Duplicate records
print("\n2. DUPLICATE RECORDS")
duplicate_count = df.duplicated().sum()
print("Duplicate rows:", duplicate_count)
print("Duplicate percentage:", round(duplicate_count / len(df) * 100, 2), "%")

# 3. Invalid severity labels
print("\n3. INVALID SEVERITY LABELS")
invalid_severity = (~df["Severity"].isin([1, 2, 3, 4])).sum()
print("Invalid severity records:", invalid_severity)

# 4. Numerical feature statistics
print("\n4. NUMERICAL FEATURE STATISTICS")
numerical_columns = [
    "Start_Lat",
    "Start_Lng",
    "Temperature(F)",
    "Humidity(%)",
    "Pressure(in)",
    "Visibility(mi)",
    "Wind_Speed(mph)",
    "Precipitation(in)",
]
display(df[numerical_columns].describe().T)

# 5. Invalid geographical coordinates
print("\n5. INVALID COORDINATES")
invalid_coordinates = (
    (~df["Start_Lat"].between(-90, 90))
    | (~df["Start_Lng"].between(-180, 180))
).sum()
print("Invalid coordinates:", invalid_coordinates)

# 6. Invalid weather measurements
print("\n6. INVALID WEATHER MEASUREMENTS")
invalid_humidity = (
    df["Humidity(%)"].notna() & ~df["Humidity(%)"].between(0, 100)
).sum()
negative_visibility = (df["Visibility(mi)"] < 0).sum()
negative_wind = (df["Wind_Speed(mph)"] < 0).sum()
negative_precipitation = (df["Precipitation(in)"] < 0).sum()

print("Invalid humidity:", invalid_humidity)
print("Negative visibility:", negative_visibility)
print("Negative wind speed:", negative_wind)
print("Negative precipitation:", negative_precipitation)

# 7. Date range
print("\n7. DATE RANGE")
dates = pd.to_datetime(df["Start_Time"], format="mixed", errors="coerce")
print("Earliest accident:", dates.min())
print("Latest accident:", dates.max())
print("Invalid dates:", dates.isna().sum())

del dates
gc.collect()

print("\nDataset quality analysis completed!")


# =========================================================
# CELL 4: Clean Suspicious Measurements
# =========================================================

print("=" * 55)
print("DATA CLEANING")
print("=" * 55)

original_rows = len(df)

limits = {
    "Temperature(F)": (-100, 140),
    "Pressure(in)": (20, 33),
    "Visibility(mi)": (0, 100),
    "Wind_Speed(mph)": (0, 200),
    "Precipitation(in)": (0, 30),
}

cleaning_report = []

for col, bounds in limits.items():
    lower = bounds[0]
    upper = bounds[1]

    invalid_mask = df[col].notna() & ~df[col].between(lower, upper)
    invalid_count = int(invalid_mask.sum())

    flag_col = col + "_invalid"
    df[flag_col] = invalid_mask.astype("int8")

    df.loc[invalid_mask, col] = np.nan

    cleaning_report.append({
        "Feature": col,
        "Suspicious Values": invalid_count,
        "Lower Limit": lower,
        "Upper Limit": upper,
    })

cleaning_report = pd.DataFrame(cleaning_report)

print("\nSuspicious measurement report:")
display(cleaning_report)

print("\nOriginal rows:", original_rows)
print("Rows after cleaning:", len(df))
print("Rows removed:", original_rows - len(df))

print("\nSeverity distribution after cleaning:")
print(df["Severity"].value_counts().sort_index())

print("\nMissing values after cleaning:")
print(df[list(limits.keys())].isnull().sum())

gc.collect()
print("\nCell 4 completed successfully!")


# =========================================================
# CELL 5: Advanced Feature Engineering
# =========================================================

print("=" * 55)
print("FEATURE ENGINEERING")
print("=" * 55)

# 1. Convert accident timestamps
df["Start_Time"] = pd.to_datetime(df["Start_Time"], format="mixed", errors="coerce")
df = df.dropna(subset=["Start_Time"]).reset_index(drop=True)

# 2. Extract time features
df["Hour"] = df["Start_Time"].dt.hour.astype("int8")
df["Month"] = df["Start_Time"].dt.month.astype("int8")
df["DayOfWeek"] = df["Start_Time"].dt.dayofweek.astype("int8")
df["Year"] = df["Start_Time"].dt.year.astype("int16")

# 3. Rush hour indicator
df["Rush_Hour"] = (
    df["Hour"].between(7, 9) | df["Hour"].between(16, 19)
).astype("int8")

# 4. Weekend indicator
df["Weekend"] = (df["DayOfWeek"] >= 5).astype("int8")

# 5. Cyclic time features
df["Hour_Sin"] = np.sin(2 * np.pi * df["Hour"] / 24).astype("float32")
df["Hour_Cos"] = np.cos(2 * np.pi * df["Hour"] / 24).astype("float32")
df["Month_Sin"] = np.sin(2 * np.pi * df["Month"] / 12).astype("float32")
df["Month_Cos"] = np.cos(2 * np.pi * df["Month"] / 12).astype("float32")

# 6. Nighttime indicator
df["Night"] = (df["Sunrise_Sunset"] == "Night").astype("int8")

# 7. Low visibility indicator
df["Low_Visibility"] = np.where(
    df["Visibility(mi)"].isna(),
    np.nan,
    (df["Visibility(mi)"] < 3).astype("float32"),
).astype("float32")

# 8. Heavy precipitation indicator
df["Heavy_Rain"] = np.where(
    df["Precipitation(in)"].isna(),
    np.nan,
    (df["Precipitation(in)"] >= 0.3).astype("float32"),
).astype("float32")

# 9. Simplified weather categories
weather = df["Weather_Condition"].fillna("Unknown").str.lower()

conditions = [
    weather.str.contains("thunder|storm", regex=True),
    weather.str.contains("snow|sleet|ice|freezing", regex=True),
    weather.str.contains("rain|drizzle|shower", regex=True),
    weather.str.contains("fog|mist|haze|smoke", regex=True),
    weather.str.contains("cloud|overcast", regex=True),
    weather.str.contains("clear|fair", regex=True),
]

choices = [
    "Storm",
    "Snow_Ice",
    "Rain",
    "Fog_Haze",
    "Cloudy",
    "Clear",
]

df["Weather_Group"] = pd.Categorical(
    np.select(conditions, choices, default="Other_Unknown")
)

del weather, conditions, choices

# 10. Darkness and low visibility interaction
df["Dark_Low_Visibility"] = (df["Night"] * df["Low_Visibility"]).astype("float32")

gc.collect()

print("\nFeature engineering completed!")
print("Dataset shape:", df.shape)

new_features = [
    "Hour", "Month", "DayOfWeek", "Year",
    "Rush_Hour", "Weekend",
    "Hour_Sin", "Hour_Cos",
    "Month_Sin", "Month_Cos",
    "Night", "Low_Visibility",
    "Heavy_Rain", "Weather_Group",
    "Dark_Low_Visibility",
]

print("\nNew features:", new_features)
print("\nWeather group distribution:")
print(df["Weather_Group"].value_counts())

print("\nMemory usage (MB):")
print(round(df.memory_usage(deep=True).sum() / (1024 ** 2), 2))

print("\nSample engineered features:")
display(df[new_features].head())


# =========================================================
# CELL 6: Chronological Data Splitting
# =========================================================

print("=" * 55)
print("CHRONOLOGICAL DATA SPLITTING")
print("=" * 55)

train_mask = df["Year"] <= 2020
val_mask = df["Year"] == 2021
test_mask = df["Year"] >= 2022

total_assigned = train_mask.sum() + val_mask.sum() + test_mask.sum()

print("\nTotal records:", len(df))
print("Assigned records:", total_assigned)

assert total_assigned == len(df), "Some records were not assigned!"
assert not (train_mask & val_mask).any()
assert not (train_mask & test_mask).any()
assert not (val_mask & test_mask).any()

split_report = pd.DataFrame({
    "Split": ["Training", "Validation", "Testing"],
    "Records": [
        int(train_mask.sum()),
        int(val_mask.sum()),
        int(test_mask.sum()),
    ],
})

split_report["Percentage"] = (split_report["Records"] / len(df) * 100).round(2)

print("\nSplit distribution:")
display(split_report)

severity_report = pd.DataFrame({
    "Training": df.loc[train_mask, "Severity"].value_counts(normalize=True),
    "Validation": df.loc[val_mask, "Severity"].value_counts(normalize=True),
    "Testing": df.loc[test_mask, "Severity"].value_counts(normalize=True),
}).fillna(0).sort_index() * 100

print("\nSeverity distribution (%):")
display(severity_report.round(2))

year_report = pd.crosstab(df["Year"], df["Severity"])
print("\nAccident records by year and severity:")
display(year_report)

print("\nDate boundaries:")
split_list = [
    ("Training", train_mask),
    ("Validation", val_mask),
    ("Testing", test_mask),
]
for name, mask in split_list:
    print(
        name,
        "| Start:",
        df.loc[mask, "Start_Time"].min(),
        "| End:",
        df.loc[mask, "Start_Time"].max(),
    )

gc.collect()
print("\nCell 6 completed successfully!")


# =========================================================
# CELL 7: Feature Selection and Preprocessing
# =========================================================

print("=" * 55)
print("FEATURE SELECTION AND PREPROCESSING")
print("=" * 55)

# 1. Numerical weather, coordinate, and time features
numerical_features = [
    "Start_Lat",
    "Start_Lng",
    "Temperature(F)",
    "Humidity(%)",
    "Pressure(in)",
    "Visibility(mi)",
    "Wind_Speed(mph)",
    "Precipitation(in)",
    "Hour",
    "Month",
    "DayOfWeek",
    "Rush_Hour",
    "Weekend",
    "Hour_Sin",
    "Hour_Cos",
    "Month_Sin",
    "Month_Cos",
    "Night",
    "Low_Visibility",
    "Heavy_Rain",
    "Dark_Low_Visibility",
]

# Add suspicious measurement indicator columns
numerical_features += [
    "Temperature(F)_invalid",
    "Pressure(in)_invalid",
    "Visibility(mi)_invalid",
    "Wind_Speed(mph)_invalid",
    "Precipitation(in)_invalid",
]

# 2. Categorical features
categorical_features = [
    "State",
    "Wind_Direction",
    "Weather_Group",
    "Sunrise_Sunset",
    "Civil_Twilight",
    "Nautical_Twilight",
    "Astronomical_Twilight",
]

# 3. Road infrastructure features
road_features = [
    "Amenity",
    "Bump",
    "Crossing",
    "Give_Way",
    "Junction",
    "No_Exit",
    "Railway",
    "Roundabout",
    "Station",
    "Stop",
    "Traffic_Calming",
    "Traffic_Signal",
    "Turning_Loop",
]

numerical_features += road_features

# 4. Combine all 46 selected features
selected_features = numerical_features + categorical_features

missing_features = []
for col in selected_features:
    if col not in df.columns:
        missing_features.append(col)

assert len(missing_features) == 0, "Missing features: " + str(missing_features)
assert len(selected_features) == len(set(selected_features)), "Duplicate feature names detected!"

# 5. Numerical preprocessing (standard models)
numerical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

# 6. Categorical preprocessing
categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)),
    ]
)

# 7. Combined preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features),
    ],
    sparse_threshold=1.0,
)

# 8. Preprocessor for tree-based models (no scaling needed)
tree_numerical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
    ]
)

tree_preprocessor = ColumnTransformer(
    transformers=[
        ("num", tree_numerical_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features),
    ],
    sparse_threshold=1.0,
)

print("\nNumerical features:", len(numerical_features))
print("Categorical features:", len(categorical_features))
print("Total selected features:", len(selected_features))
print("\nPreprocessing pipelines created successfully!")
print("Standard pipeline: Median Imputation -> Scaling -> One-Hot Encoding")
print("Tree pipeline: Median Imputation -> One-Hot Encoding")
print("\nCell 7 completed successfully!")


# =========================================================
# CELL 8: Training Preparation and Balanced Weights
# =========================================================

print("=" * 55)
print("TRAINING DATA PREPARATION")
print("=" * 55)

train_idx = np.flatnonzero(train_mask.to_numpy())
val_idx = np.flatnonzero(val_mask.to_numpy())
test_idx = np.flatnonzero(test_mask.to_numpy())

print("\nTraining records:", len(train_idx))
print("Validation records:", len(val_idx))
print("Testing records:", len(test_idx))

y_train_full = df["Severity"].iloc[train_idx].to_numpy()
classes = np.unique(y_train_full)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train_full,
)

class_weights = dict(zip(classes.tolist(), weights.tolist()))

print("\nClass weights:")
for severity, weight in class_weights.items():
    print("Severity", severity, ":", round(weight, 4))

MAX_SAMPLE_SIZE = 200000

if len(train_idx) > MAX_SAMPLE_SIZE:
    sample_idx, _ = train_test_split(
        train_idx,
        train_size=MAX_SAMPLE_SIZE,
        stratify=y_train_full,
        random_state=RANDOM_STATE,
    )
else:
    sample_idx = train_idx.copy()

sample_labels = df["Severity"].iloc[sample_idx]
print("\nTraining subset size:", len(sample_idx))
print("\nSubset severity distribution (%):")
print((sample_labels.value_counts(normalize=True).sort_index() * 100).round(2))

assert len(np.intersect1d(train_idx, val_idx)) == 0
assert len(np.intersect1d(train_idx, test_idx)) == 0
assert len(np.intersect1d(val_idx, test_idx)) == 0
assert np.isin(sample_idx, train_idx).all()

print("\nNo overlap between splits.")
print("Selected features:", len(selected_features))

del y_train_full, sample_labels
gc.collect()
print("\nCell 8 completed successfully!")


# =========================================================
# CELL 8A: Class Imbalance Handling Strategies
# =========================================================

print("=" * 55)
print("CLASS IMBALANCE HANDLING")
print("=" * 55)

rng = np.random.RandomState(RANDOM_STATE)

original_idx = np.asarray(sample_idx)
original_labels = df["Severity"].iloc[original_idx]

print("\n1. ORIGINAL TRAINING DISTRIBUTION")
print(original_labels.value_counts().sort_index())

class_indices = {}
for severity in [1, 2, 3, 4]:
    class_indices[severity] = original_idx[original_labels.to_numpy() == severity]


def sample_class(severity, target_count):
    indices = class_indices[severity]
    replace = target_count > len(indices)
    return rng.choice(indices, size=target_count, replace=replace)


# Moderate oversampling
moderate_targets = {
    1: 20000,
    2: len(class_indices[2]),
    3: len(class_indices[3]),
    4: 20000,
}

moderate_parts = []
for severity, count in moderate_targets.items():
    moderate_parts.append(sample_class(severity, count))

moderate_idx = np.concatenate(moderate_parts)
rng.shuffle(moderate_idx)

print("\n2. MODERATE OVERSAMPLING")
print(df["Severity"].iloc[moderate_idx].value_counts().sort_index())

# Hybrid sampling
hybrid_targets = {
    1: 20000,
    2: min(80000, len(class_indices[2])),
    3: min(40000, len(class_indices[3])),
    4: 20000,
}

hybrid_parts = []
for severity, count in hybrid_targets.items():
    hybrid_parts.append(sample_class(severity, count))

hybrid_idx = np.concatenate(hybrid_parts)
rng.shuffle(hybrid_idx)

print("\n3. HYBRID SAMPLING")
print(df["Severity"].iloc[hybrid_idx].value_counts().sort_index())

training_configs = {
    "Original": original_idx,
    "Moderate_Oversampling": moderate_idx,
    "Hybrid_Sampling": hybrid_idx,
    "Original_Weighted": original_idx,
}

comparison_df = pd.DataFrame()
for name, indices in training_configs.items():
    counts = df["Severity"].iloc[indices].value_counts().reindex([1, 2, 3, 4], fill_value=0)
    comparison_df[name] = counts

print("\nTRAINING CONFIGURATION COMPARISON")
display(comparison_df)

print("\nTotal records per configuration:")
for name, indices in training_configs.items():
    print(name, ":", len(indices))

for name, indices in training_configs.items():
    assert np.isin(indices, train_idx).all(), name + " contains non-training records!"

print("\nAll configurations contain training records only.")
gc.collect()
print("\nCell 8A completed successfully!")


# Shared fixed validation subset for fair algorithm comparison
val_sample_idx = rng.choice(val_idx, size=min(50000, len(val_idx)), replace=False)
X_val = df.iloc[val_sample_idx][selected_features]
y_val = df.iloc[val_sample_idx]["Severity"]


# =========================================================
# CELL 9: Logistic Regression Model Comparison
# =========================================================

print("\n" + "=" * 55)
print("CELL 9: LOGISTIC REGRESSION")
print("=" * 55)

lr_results = []
lr_models = {}

for name, indices in training_configs.items():
    print("\nTraining Logistic Regression:", name)

    if len(indices) > 50000:
        chosen, _ = train_test_split(
            np.arange(len(indices)),
            train_size=50000,
            stratify=df["Severity"].iloc[indices],
            random_state=RANDOM_STATE,
        )
        run_indices = indices[chosen]
    else:
        run_indices = indices

    X_train = df.iloc[run_indices][selected_features]
    y_train = df.iloc[run_indices]["Severity"]

    if name == "Original_Weighted":
        weights = "balanced"
    else:
        weights = None

    model = Pipeline([
        ("preprocessing", clone(preprocessor)),
        ("classifier", LogisticRegression(
            max_iter=300,
            class_weight=weights,
            solver="lbfgs",
            random_state=RANDOM_STATE,
        )),
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_val)

    recalls = recall_score(
        y_val, predictions,
        labels=[1, 2, 3, 4],
        average=None,
        zero_division=0,
    )

    lr_results.append({
        "Strategy": name,
        "Accuracy": accuracy_score(y_val, predictions),
        "Macro_F1": f1_score(y_val, predictions, average="macro", zero_division=0),
        "Balanced_Accuracy": balanced_accuracy_score(y_val, predictions),
        "Severity_1_Recall": recalls[0],
        "Severity_4_Recall": recalls[3],
    })

    lr_models[name] = model
    del X_train, y_train

lr_results = pd.DataFrame(lr_results)
print("\nLogistic Regression Results:")
display(lr_results.round(4))

best_strategy = lr_results.loc[lr_results["Macro_F1"].idxmax(), "Strategy"]
best_lr_model = lr_models[best_strategy]
print("\nBest Logistic Regression strategy:", best_strategy)

best_predictions = best_lr_model.predict(X_val)
cm = confusion_matrix(y_val, best_predictions, labels=[1, 2, 3, 4])
print("\nConfusion Matrix:")
display(pd.DataFrame(
    cm,
    index=["Actual 1", "Actual 2", "Actual 3", "Actual 4"],
    columns=["Pred 1", "Pred 2", "Pred 3", "Pred 4"],
))
print("\nCell 9 completed!")


# =========================================================
# CELL 10: Decision Tree Model Comparison
# =========================================================

print("\n" + "=" * 55)
print("CELL 10: DECISION TREE")
print("=" * 55)

dt_results = []
dt_models = {}

for name, indices in training_configs.items():
    print("Training Decision Tree:", name)

    X_train = df.iloc[indices][selected_features]
    y_train = df.iloc[indices]["Severity"]

    if name == "Original_Weighted":
        weights = "balanced"
    else:
        weights = None

    model = Pipeline([
        ("preprocessing", clone(tree_preprocessor)),
        ("classifier", DecisionTreeClassifier(
            max_depth=15,
            min_samples_leaf=20,
            class_weight=weights,
            random_state=RANDOM_STATE,
        )),
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_val)

    recalls = recall_score(
        y_val, predictions,
        labels=[1, 2, 3, 4],
        average=None,
        zero_division=0,
    )

    dt_results.append({
        "Strategy": name,
        "Accuracy": accuracy_score(y_val, predictions),
        "Macro_F1": f1_score(y_val, predictions, average="macro", zero_division=0),
        "Balanced_Accuracy": balanced_accuracy_score(y_val, predictions),
        "Severity_1_Recall": recalls[0],
        "Severity_4_Recall": recalls[3],
    })

    dt_models[name] = model
    del X_train, y_train

dt_results = pd.DataFrame(dt_results)
print("\nDecision Tree Results:")
display(dt_results.round(4))

best_dt_strategy = dt_results.loc[dt_results["Macro_F1"].idxmax(), "Strategy"]
best_dt_model = dt_models[best_dt_strategy]
print("\nBest Decision Tree Strategy:", best_dt_strategy)

dt_predictions = best_dt_model.predict(X_val)
cm = confusion_matrix(y_val, dt_predictions, labels=[1, 2, 3, 4])
print("\nConfusion Matrix:")
display(pd.DataFrame(
    cm,
    index=["Actual 1", "Actual 2", "Actual 3", "Actual 4"],
    columns=["Pred 1", "Pred 2", "Pred 3", "Pred 4"],
))
print("\nCell 10 completed successfully!")


# =========================================================
# CELL 11: Random Forest Model Comparison
# =========================================================

print("\n" + "=" * 55)
print("CELL 11: RANDOM FOREST")
print("=" * 55)

rf_results = []
best_rf_model = None
best_rf_score = -1
best_rf_strategy = None

for name, indices in training_configs.items():
    print("\nTraining Random Forest:", name)

    X_train = df.iloc[indices][selected_features]
    y_train = df.iloc[indices]["Severity"]

    if name == "Original_Weighted":
        weights = "balanced"
    else:
        weights = None

    model = Pipeline([
        ("preprocessing", clone(tree_preprocessor)),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_leaf=10,
            class_weight=weights,
            n_jobs=2,
            random_state=RANDOM_STATE,
        )),
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_val)

    recalls = recall_score(
        y_val, predictions,
        labels=[1, 2, 3, 4],
        average=None,
        zero_division=0,
    )

    macro_f1 = f1_score(y_val, predictions, average="macro", zero_division=0)

    rf_results.append({
        "Strategy": name,
        "Accuracy": accuracy_score(y_val, predictions),
        "Macro_F1": macro_f1,
        "Balanced_Accuracy": balanced_accuracy_score(y_val, predictions),
        "Severity_1_Recall": recalls[0],
        "Severity_4_Recall": recalls[3],
    })

    if macro_f1 > best_rf_score:
        best_rf_score = macro_f1
        best_rf_strategy = name
        best_rf_model = model

    del X_train, y_train, model
    gc.collect()

rf_results = pd.DataFrame(rf_results)
print("\nRandom Forest Results:")
display(rf_results.round(4))
print("\nBest Strategy:", best_rf_strategy)

rf_predictions = best_rf_model.predict(X_val)
cm = confusion_matrix(y_val, rf_predictions, labels=[1, 2, 3, 4])
print("\nConfusion Matrix:")
display(pd.DataFrame(
    cm,
    index=["Actual 1", "Actual 2", "Actual 3", "Actual 4"],
    columns=["Pred 1", "Pred 2", "Pred 3", "Pred 4"],
))
print("\nCell 11 completed successfully!")


# =========================================================
# CELL 12: Extra Trees Model Comparison
# =========================================================

print("\n" + "=" * 55)
print("CELL 12: EXTRA TREES")
print("=" * 55)

et_results = []
best_et_model = None
best_et_score = -1
best_et_strategy = None

for name, indices in training_configs.items():
    print("\nTraining Extra Trees:", name)

    X_train = df.iloc[indices][selected_features]
    y_train = df.iloc[indices]["Severity"]

    if name == "Original_Weighted":
        weights = "balanced"
    else:
        weights = None

    model = Pipeline([
        ("preprocessing", clone(tree_preprocessor)),
        ("classifier", ExtraTreesClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_leaf=10,
            class_weight=weights,
            n_jobs=2,
            random_state=RANDOM_STATE,
        )),
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_val)

    recalls = recall_score(
        y_val, predictions,
        labels=[1, 2, 3, 4],
        average=None,
        zero_division=0,
    )

    macro_f1 = f1_score(y_val, predictions, average="macro", zero_division=0)

    et_results.append({
        "Strategy": name,
        "Accuracy": accuracy_score(y_val, predictions),
        "Macro_F1": macro_f1,
        "Balanced_Accuracy": balanced_accuracy_score(y_val, predictions),
        "Severity_1_Recall": recalls[0],
        "Severity_4_Recall": recalls[3],
    })

    if macro_f1 > best_et_score:
        best_et_score = macro_f1
        best_et_strategy = name
        best_et_model = model

    del X_train, y_train, model
    gc.collect()

et_results = pd.DataFrame(et_results)
print("\nExtra Trees Results:")
display(et_results.round(4))
print("\nBest Strategy:", best_et_strategy)

et_predictions = best_et_model.predict(X_val)
cm = confusion_matrix(y_val, et_predictions, labels=[1, 2, 3, 4])
print("\nConfusion Matrix:")
display(pd.DataFrame(
    cm,
    index=["Actual 1", "Actual 2", "Actual 3", "Actual 4"],
    columns=["Pred 1", "Pred 2", "Pred 3", "Pred 4"],
))
print("\nCell 12 completed successfully!")


# =========================================================
# CELL 13: KNN Model Comparison
# =========================================================

print("\n" + "=" * 55)
print("CELL 13: K-NEAREST NEIGHBORS (KNN)")
print("=" * 55)

KNN_TRAIN_SIZE = 20000
KNN_VAL_SIZE = 3000

knn_val_idx, _ = train_test_split(
    val_sample_idx,
    train_size=min(KNN_VAL_SIZE, len(val_sample_idx) - 1),
    stratify=df["Severity"].iloc[val_sample_idx],
    random_state=RANDOM_STATE,
)

X_knn_val = df.iloc[knn_val_idx][selected_features]
y_knn_val = df.iloc[knn_val_idx]["Severity"]

knn_results = []
best_knn_model = None
best_knn_score = -1
best_knn_strategy = None

for name, indices in training_configs.items():
    if len(indices) > KNN_TRAIN_SIZE:
        chosen, _ = train_test_split(
            np.arange(len(indices)),
            train_size=KNN_TRAIN_SIZE,
            stratify=df["Severity"].iloc[indices],
            random_state=RANDOM_STATE,
        )
        run_indices = indices[chosen]
    else:
        run_indices = indices

    print("\nTraining KNN:", name)

    X_train = df.iloc[run_indices][selected_features]
    y_train = df.iloc[run_indices]["Severity"]

    model = Pipeline([
        ("preprocessing", clone(preprocessor)),
        ("classifier", KNeighborsClassifier(
            n_neighbors=15,
            weights="distance",
            algorithm="brute",
            n_jobs=2,
        )),
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_knn_val)

    recalls = recall_score(
        y_knn_val, predictions,
        labels=[1, 2, 3, 4],
        average=None,
        zero_division=0,
    )

    macro_f1 = f1_score(y_knn_val, predictions, average="macro", zero_division=0)

    knn_results.append({
        "Strategy": name,
        "Accuracy": accuracy_score(y_knn_val, predictions),
        "Macro_F1": macro_f1,
        "Balanced_Accuracy": balanced_accuracy_score(y_knn_val, predictions),
        "Severity_1_Recall": recalls[0],
        "Severity_4_Recall": recalls[3],
    })

    if macro_f1 > best_knn_score:
        best_knn_score = macro_f1
        best_knn_strategy = name
        best_knn_model = model

    del X_train, y_train, model
    gc.collect()

knn_results = pd.DataFrame(knn_results)
print("\nKNN Results:")
display(knn_results.round(4))
print("\nBest Strategy:", best_knn_strategy)

knn_predictions = best_knn_model.predict(X_knn_val)
cm = confusion_matrix(y_knn_val, knn_predictions, labels=[1, 2, 3, 4])
print("\nConfusion Matrix:")
display(pd.DataFrame(
    cm,
    index=["Actual 1", "Actual 2", "Actual 3", "Actual 4"],
    columns=["Pred 1", "Pred 2", "Pred 3", "Pred 4"],
))
print("\nCell 13 completed successfully!")


# =========================================================
# CELL 14: SVM Model Comparison
# =========================================================

print("\n" + "=" * 55)
print("CELL 14: LINEAR SVM")
print("=" * 55)

svm_results = []
best_svm_model = None
best_svm_score = -1
best_svm_strategy = None

X_svm_val = X_val
y_svm_val = y_val

for name, indices in training_configs.items():
    print("\nTraining Linear SVM:", name)

    if len(indices) > 50000:
        chosen, _ = train_test_split(
            np.arange(len(indices)),
            train_size=50000,
            stratify=df["Severity"].iloc[indices],
            random_state=RANDOM_STATE,
        )
        run_indices = indices[chosen]
    else:
        run_indices = indices

    X_train = df.iloc[run_indices][selected_features]
    y_train = df.iloc[run_indices]["Severity"]

    if name == "Original_Weighted":
        weights = "balanced"
    else:
        weights = None

    model = Pipeline([
        ("preprocessing", clone(preprocessor)),
        ("classifier", LinearSVC(
            C=1.0,
            class_weight=weights,
            dual=False,
            max_iter=3000,
            random_state=RANDOM_STATE,
        )),
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_svm_val)

    recalls = recall_score(
        y_svm_val, predictions,
        labels=[1, 2, 3, 4],
        average=None,
        zero_division=0,
    )

    macro_f1 = f1_score(y_svm_val, predictions, average="macro", zero_division=0)

    svm_results.append({
        "Strategy": name,
        "Accuracy": accuracy_score(y_svm_val, predictions),
        "Macro_F1": macro_f1,
        "Balanced_Accuracy": balanced_accuracy_score(y_svm_val, predictions),
        "Severity_1_Recall": recalls[0],
        "Severity_4_Recall": recalls[3],
    })

    if macro_f1 > best_svm_score:
        best_svm_score = macro_f1
        best_svm_strategy = name
        best_svm_model = model

    del X_train, y_train, model
    gc.collect()

svm_results = pd.DataFrame(svm_results)
print("\nSVM Results:")
display(svm_results.round(4))
print("\nBest Strategy:", best_svm_strategy)

svm_predictions = best_svm_model.predict(X_svm_val)
cm = confusion_matrix(y_svm_val, svm_predictions, labels=[1, 2, 3, 4])
print("\nConfusion Matrix:")
display(pd.DataFrame(
    cm,
    index=["Actual 1", "Actual 2", "Actual 3", "Actual 4"],
    columns=["Pred 1", "Pred 2", "Pred 3", "Pred 4"],
))
print("\nCell 14 completed successfully!")


# =========================================================
# CELL 15: Naive Bayes Model Comparison
# =========================================================

print("\n" + "=" * 55)
print("CELL 15: GAUSSIAN NAIVE BAYES")
print("=" * 55)

nb_results = []
best_nb_model = None
best_nb_score = -1
best_nb_strategy = None

# GaussianNB needs dense input, so we use numerical features
nb_features = numerical_features
X_nb_val = df.iloc[val_sample_idx][nb_features]
y_nb_val = df.iloc[val_sample_idx]["Severity"]

for name, indices in training_configs.items():
    print("\nTraining Naive Bayes:", name)

    X_train = df.iloc[indices][nb_features]
    y_train = df.iloc[indices]["Severity"]

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", GaussianNB()),
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_nb_val)

    recalls = recall_score(
        y_nb_val, predictions,
        labels=[1, 2, 3, 4],
        average=None,
        zero_division=0,
    )

    macro_f1 = f1_score(y_nb_val, predictions, average="macro", zero_division=0)

    nb_results.append({
        "Strategy": name,
        "Accuracy": accuracy_score(y_nb_val, predictions),
        "Macro_F1": macro_f1,
        "Balanced_Accuracy": balanced_accuracy_score(y_nb_val, predictions),
        "Severity_1_Recall": recalls[0],
        "Severity_4_Recall": recalls[3],
    })

    if macro_f1 > best_nb_score:
        best_nb_score = macro_f1
        best_nb_strategy = name
        best_nb_model = model

    del X_train, y_train, model
    gc.collect()

nb_results = pd.DataFrame(nb_results)
print("\nNaive Bayes Results:")
display(nb_results.round(4))
print("\nBest Strategy:", best_nb_strategy)

nb_predictions = best_nb_model.predict(X_nb_val)
cm = confusion_matrix(y_nb_val, nb_predictions, labels=[1, 2, 3, 4])
print("\nConfusion Matrix:")
display(pd.DataFrame(
    cm,
    index=["Actual 1", "Actual 2", "Actual 3", "Actual 4"],
    columns=["Pred 1", "Pred 2", "Pred 3", "Pred 4"],
))
print("\nCell 15 completed successfully!")


# =========================================================
# CELL 16: Compare All ML Algorithms
# =========================================================

print("\n" + "=" * 55)
print("CELL 16: COMPARE ALL 7 ML ALGORITHMS")
print("=" * 55)

models = {
    "Logistic Regression": best_lr_model,
    "Decision Tree": best_dt_model,
    "Random Forest": best_rf_model,
    "Extra Trees": best_et_model,
    "KNN": best_knn_model,
    "Linear SVM": best_svm_model,
    "Naive Bayes": best_nb_model,
}

comparison = []

for name, model in models.items():
    print("Evaluating:", name)

    if name == "Naive Bayes":
        predictions = model.predict(X_val[nb_features])
    else:
        predictions = model.predict(X_val)

    recalls = recall_score(
        y_val, predictions,
        labels=[1, 2, 3, 4],
        average=None,
        zero_division=0,
    )

    comparison.append({
        "Algorithm": name,
        "Accuracy": accuracy_score(y_val, predictions),
        "Macro_F1": f1_score(y_val, predictions, average="macro", zero_division=0),
        "Balanced_Accuracy": balanced_accuracy_score(y_val, predictions),
        "Severity_1_Recall": recalls[0],
        "Severity_4_Recall": recalls[3],
    })

model_comparison = pd.DataFrame(comparison)
model_comparison = model_comparison.sort_values("Macro_F1", ascending=False).reset_index(drop=True)

print("\nFINAL MODEL COMPARISON")
display(model_comparison.round(4))

best_algorithm = model_comparison.iloc[0]["Algorithm"]
best_model = models[best_algorithm]
print("\nBest Algorithm:", best_algorithm)

plt.figure(figsize=(10, 5))
plt.bar(model_comparison["Algorithm"], model_comparison["Macro_F1"])
plt.title("ML Algorithm Comparison - Macro F1")
plt.ylabel("Macro F1 Score")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.close()

print("\nCell 16 completed successfully!")


# =========================================================
# CELL 17: Investigate Severity Distribution Shift
# =========================================================

print("\n" + "=" * 55)
print("CELL 17: SEVERITY DISTRIBUTION SHIFT")
print("=" * 55)

distribution = pd.DataFrame({
    "Training": df.loc[train_mask, "Severity"].value_counts(normalize=True),
    "Validation": df.loc[val_mask, "Severity"].value_counts(normalize=True),
    "Testing": df.loc[test_mask, "Severity"].value_counts(normalize=True),
}).fillna(0).sort_index() * 100

print("Severity Distribution Across Time Periods (%)")
display(distribution.round(2))

distribution.plot(kind="bar", figsize=(9, 5))
plt.title("Severity Distribution Shift Over Time")
plt.xlabel("Accident Severity")
plt.ylabel("Percentage of Accidents")
plt.xticks(rotation=0)
plt.legend(title="Dataset")
plt.tight_layout()
plt.close()

print("\nTraining vs Validation Difference (%)")
shift = distribution["Validation"] - distribution["Training"]
display(shift.to_frame("Percentage Point Change").round(2))

print("\nCell 17 completed successfully!")


# =========================================================
# CELL 18: Year-wise Severity Analysis
# =========================================================

print("\n" + "=" * 55)
print("CELL 18: YEAR-WISE SEVERITY ANALYSIS")
print("=" * 55)

year_counts = pd.crosstab(df["Year"], df["Severity"])
year_percent = year_counts.div(year_counts.sum(axis=1), axis=0) * 100

print("Year-wise Accident Counts:")
display(year_counts)

print("\nYear-wise Severity Percentages:")
display(year_percent.round(2))

year_percent.plot(kind="line", marker="o", figsize=(10, 5))
plt.title("Accident Severity Distribution by Year")
plt.xlabel("Year")
plt.ylabel("Percentage of Accidents")
plt.xticks(year_percent.index)
plt.grid(alpha=0.3)
plt.legend(title="Severity")
plt.tight_layout()
plt.close()

print("\nCell 18 completed successfully!")


# =========================================================
# CELL 20: Hyperparameter Tuning
# =========================================================

print("\n" + "=" * 55)
print("CELL 20: HYPERPARAMETER TUNING")
print("=" * 55)

candidates = {
    "Linear SVM": (LinearSVC, preprocessor, [0.1, 1, 10]),
    "Logistic Regression": (LogisticRegression, preprocessor, [0.1, 1, 10]),
    "Decision Tree": (DecisionTreeClassifier, tree_preprocessor, [8, 15, 25]),
}

best_strategies_map = {
    "Linear SVM": best_svm_strategy,
    "Logistic Regression": best_strategy,
    "Decision Tree": best_dt_strategy,
}

tuning_results = []
tuned_models = {}

for name, candidate_info in candidates.items():
    algorithm = candidate_info[0]
    prep = candidate_info[1]
    values = candidate_info[2]

    strategy = best_strategies_map[name]
    indices = training_configs[strategy]

    if name in ("Linear SVM", "Logistic Regression") and len(indices) > 50000:
        chosen, _ = train_test_split(
            np.arange(len(indices)),
            train_size=50000,
            stratify=df["Severity"].iloc[indices],
            random_state=RANDOM_STATE,
        )
        run_indices = indices[chosen]
    else:
        run_indices = indices

    if strategy == "Original_Weighted":
        weights = "balanced"
    else:
        weights = None

    X_train = df.iloc[run_indices][selected_features]
    y_train = df.iloc[run_indices]["Severity"]

    for value in values:
        if name == "Decision Tree":
            classifier = algorithm(
                max_depth=value,
                min_samples_leaf=20,
                class_weight=weights,
                random_state=RANDOM_STATE,
            )
        elif name == "Linear SVM":
            classifier = algorithm(
                C=value,
                class_weight=weights,
                dual=False,
                max_iter=3000,
                random_state=RANDOM_STATE,
            )
        else:
            classifier = algorithm(
                C=value,
                class_weight=weights,
                solver="lbfgs",
                max_iter=300,
                random_state=RANDOM_STATE,
            )

        model = Pipeline([
            ("preprocessing", clone(prep)),
            ("classifier", classifier),
        ])

        model.fit(X_train, y_train)
        predictions = model.predict(X_val)

        score = f1_score(y_val, predictions, average="macro", zero_division=0)

        tuning_results.append({
            "Algorithm": name,
            "Parameter": value,
            "Macro_F1": score,
        })

        if name not in tuned_models or score > tuned_models[name][0]:
            tuned_models[name] = (score, model)

        print(name, value, "Macro-F1:", round(score, 4))
        gc.collect()

tuning_results = pd.DataFrame(tuning_results)
print("\nHyperparameter Tuning Results:")
display(tuning_results.sort_values("Macro_F1", ascending=False).round(4))
print("\nCell 20 completed successfully!")


# =========================================================
# CELL 21: Compare Tuned Models
# =========================================================

print("\n" + "=" * 55)
print("CELL 21: COMPARE TUNED MODELS")
print("=" * 55)

results = []

for name, item in tuned_models.items():
    model = item[1]
    predictions = model.predict(X_val)

    recalls = recall_score(
        y_val,
        predictions,
        labels=[1, 2, 3, 4],
        average=None,
        zero_division=0,
    )

    results.append({
        "Algorithm": name,
        "Accuracy": accuracy_score(y_val, predictions),
        "Macro_F1": f1_score(y_val, predictions, average="macro", zero_division=0),
        "Balanced_Accuracy": balanced_accuracy_score(y_val, predictions),
        "Severity_1_Recall": recalls[0],
        "Severity_4_Recall": recalls[3],
    })

tuned_comparison = pd.DataFrame(results)
tuned_comparison = tuned_comparison.sort_values("Macro_F1", ascending=False).reset_index(drop=True)

print("TUNED MODEL COMPARISON")
display(tuned_comparison.round(4))

original_scores = model_comparison.set_index("Algorithm")["Macro_F1"]
improvement = tuned_comparison[["Algorithm", "Macro_F1"]].copy()
improvement["Original_Macro_F1"] = improvement["Algorithm"].map(original_scores)
improvement["Improvement"] = improvement["Macro_F1"] - improvement["Original_Macro_F1"]

print("\nTUNING IMPROVEMENT")
display(improvement.round(4))

best_tuned_name = tuned_comparison.iloc[0]["Algorithm"]
best_tuned_model = tuned_models[best_tuned_name][1]

print("\nBest Tuned Algorithm:", best_tuned_name)
print("Macro-F1:", round(tuned_comparison.iloc[0]["Macro_F1"], 4))
print("\nCell 21 completed successfully!")


# =========================================================
# CELL 22: Confusion Matrix and Error Analysis
# =========================================================

print("\n" + "=" * 55)
print("CELL 22: CONFUSION MATRIX & ERROR ANALYSIS")
print("=" * 55)

model = best_tuned_model
y_pred = model.predict(X_val)

print("CLASSIFICATION REPORT (VALIDATION)")
print(classification_report(y_val, y_pred, labels=[1, 2, 3, 4], zero_division=0))

cm_val = confusion_matrix(y_val, y_pred, labels=[1, 2, 3, 4])
disp = ConfusionMatrixDisplay(confusion_matrix=cm_val, display_labels=[1, 2, 3, 4])
disp.plot(cmap="Blues", values_format="d")
plt.title("Confusion Matrix - " + best_tuned_name)
plt.tight_layout()
plt.close()

error_results = []
for i, severity in enumerate([1, 2, 3, 4]):
    TP = cm_val[i, i]
    FP = cm_val[:, i].sum() - TP
    FN = cm_val[i, :].sum() - TP
    error_results.append({
        "Severity": severity,
        "True_Positive": TP,
        "False_Positive": FP,
        "False_Negative": FN,
    })

error_table = pd.DataFrame(error_results)
print("\nFALSE POSITIVE AND FALSE NEGATIVE ANALYSIS")
display(error_table)
print("\nCell 22 completed successfully!")


# =========================================================
# CELL 23: Feature Importance and Risk Factor Analysis
# =========================================================

print("\n" + "=" * 55)
print("CELL 23: FEATURE IMPORTANCE & RISK FACTORS")
print("=" * 55)

sample_size = min(3000, len(X_val))
X_sample = X_val.sample(n=sample_size, random_state=RANDOM_STATE)
y_sample = y_val.loc[X_sample.index]

importance = permutation_importance(
    best_tuned_model,
    X_sample,
    y_sample,
    scoring=make_scorer(
        f1_score,
        average="macro",
        labels=[1, 2, 3, 4],
        zero_division=0,
    ),
    n_repeats=3,
    random_state=RANDOM_STATE,
    n_jobs=1,
)

feature_importance = pd.DataFrame({
    "Feature": X_sample.columns,
    "Importance": importance.importances_mean,
}).sort_values("Importance", ascending=False)

print("TOP 15 IMPORTANT FEATURES")
display(feature_importance.head(15).round(4))

top_features = feature_importance.head(15)
plt.figure(figsize=(10, 6))
plt.barh(top_features["Feature"][::-1], top_features["Importance"][::-1])
plt.title("Top 15 Features - " + best_tuned_name)
plt.xlabel("Decrease in Macro-F1 When Feature Is Shuffled")
plt.ylabel("Features")
plt.tight_layout()
plt.close()

print("\nCell 23 completed successfully!")


# =========================================================
# CELL 24: Final Model Testing (>= 2022)
# =========================================================

print("\n" + "=" * 55)
print("CELL 24: FINAL MODEL TESTING (UNSEEN >=2022 DATA)")
print("=" * 55)

final_model = best_tuned_model

X_test = df.loc[test_mask, selected_features]
y_test = df.loc[test_mask, "Severity"]

y_test_pred = final_model.predict(X_test)

accuracy = accuracy_score(y_test, y_test_pred)
macro_f1 = f1_score(
    y_test,
    y_test_pred,
    labels=[1, 2, 3, 4],
    average="macro",
    zero_division=0,
)
balanced_acc = balanced_accuracy_score(y_test, y_test_pred)
recalls = recall_score(
    y_test,
    y_test_pred,
    labels=[1, 2, 3, 4],
    average=None,
    zero_division=0,
)

final_results = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Macro F1",
        "Balanced Accuracy",
        "Severity 1 Recall",
        "Severity 4 Recall",
    ],
    "Score": [
        accuracy,
        macro_f1,
        balanced_acc,
        recalls[0],
        recalls[3],
    ],
})

print("FINAL TEST RESULTS")
print("Selected Model:", best_tuned_name)
display(final_results.round(4))

print("\nTEST DATA SEVERITY COUNTS")
display(y_test.value_counts().reindex([1, 2, 3, 4], fill_value=0).sort_index())

print("\nFINAL CLASSIFICATION REPORT")
print(classification_report(y_test, y_test_pred, labels=[1, 2, 3, 4], zero_division=0))

cm = confusion_matrix(y_test, y_test_pred, labels=[1, 2, 3, 4])
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[1, 2, 3, 4])
disp.plot(cmap="Blues", values_format="d")
plt.title("Final Test Confusion Matrix - " + best_tuned_name)
plt.tight_layout()
plt.close()

print("\nCell 24 completed successfully!")


# =========================================================
# CELL 25: Save Final AcciRisk Model & Metrics JSON
# =========================================================

print("\n" + "=" * 55)
print("CELL 25: SAVE MODEL, FEATURES, AND METRICS")
print("=" * 55)

model_folder = os.path.join(PROJECT_DIR, "models")
os.makedirs(model_folder, exist_ok=True)

model_path = os.path.join(model_folder, "saferoute_best_model.joblib")
joblib.dump(final_model, model_path)

features_path = os.path.join(model_folder, "saferoute_features.joblib")
joblib.dump(selected_features, features_path)

algo_summary_list = []
for _, r in model_comparison.iterrows():
    algo_summary_list.append({
        "algorithm": str(r["Algorithm"]),
        "accuracy": round(float(r["Accuracy"]), 4),
        "macro_f1": round(float(r["Macro_F1"]), 4),
        "balanced_accuracy": round(float(r["Balanced_Accuracy"]), 4),
        "severity_1_recall": round(float(r["Severity_1_Recall"]), 4),
        "severity_4_recall": round(float(r["Severity_4_Recall"]), 4),
    })

top_feature_list = []
for _, r in feature_importance.head(10).iterrows():
    top_feature_list.append({
        "feature": str(r["Feature"]),
        "importance": round(float(r["Importance"]), 4),
    })

metrics_summary = {
    "dataset_rows": int(len(df)),
    "feature_count": int(len(selected_features)),
    "split_counts": {
        "train_le_2020": int(train_mask.sum()),
        "val_2021": int(val_mask.sum()),
        "test_ge_2022": int(test_mask.sum()),
    },
    "selected_model": str(best_tuned_name),
    "test_metrics": {
        "accuracy": round(float(accuracy), 4),
        "macro_f1": round(float(macro_f1), 4),
        "balanced_accuracy": round(float(balanced_acc), 4),
        "per_class_recall": {
            "severity_1": round(float(recalls[0]), 4),
            "severity_2": round(float(recalls[1]), 4),
            "severity_3": round(float(recalls[2]), 4),
            "severity_4": round(float(recalls[3]), 4),
        },
        "confusion_matrix": cm.tolist(),
    },
    "algorithm_comparison": algo_summary_list,
    "top_features": top_feature_list,
}

metrics_path = os.path.join(model_folder, "model_metrics.json")
with open(metrics_path, "w") as mf:
    json.dump(metrics_summary, mf, indent=2)

print("Model saved successfully!")
print("Model path:", model_path)
print("Features path:", features_path)
print("Metrics JSON path:", metrics_path)


# =========================================================
# CELL 26: Generate Real Test Request JSON for FastAPI
# =========================================================

print("\n" + "=" * 55)
print("CELL 26: GENERATE FASTAPI TEST INPUT")
print("=" * 55)

sample = X_test.iloc[[0]].copy()
sample = sample.astype(object)
sample = sample.where(pd.notna(sample), None)

request_data = {
    "data": sample.iloc[0].to_dict(),
}

json_path = os.path.join(PROJECT_DIR, "test_request.json")
with open(json_path, "w") as file:
    json.dump(request_data, file, indent=4, default=str)

expected_prediction = int(final_model.predict(X_test.iloc[[0]])[0])

print("Test JSON saved successfully!")
print("File:", json_path)
print("Total features:", len(request_data["data"]))
print("Expected prediction:", expected_prediction)


# =========================================================
# CELL 27: Model Parameters, Tree Structure & Criterion Check
# =========================================================

print("\n" + "=" * 55)
print("CELL 27: MODEL PARAMETERS & DECISION TREE INSPECTION")
print("=" * 55)


def get_classifier(fitted_pipe):
    if hasattr(fitted_pipe, "named_steps"):
        return fitted_pipe.named_steps.get("classifier", fitted_pipe.steps[-1][1])
    return fitted_pipe


parameter_rows = []
for name, fitted_model in models.items():
    classifier = get_classifier(fitted_model)
    params = classifier.get_params()
    parameter_rows.append({
        "Algorithm": name,
        "Criterion": params.get("criterion", "Not applicable"),
        "Max Depth": params.get("max_depth", "Not applicable"),
        "Min Samples Leaf": params.get("min_samples_leaf", "Not applicable"),
        "Trees": params.get("n_estimators", "Not applicable"),
        "Class Weight": str(params.get("class_weight", "Not applicable")),
    })

parameter_table = pd.DataFrame(parameter_rows)
comparison_with_parameters = model_comparison.merge(parameter_table, on="Algorithm", how="left")
print("MODEL COMPARISON WITH ORIGINAL PARAMETERS")
display(comparison_with_parameters.round(4))

original_tree_model = models["Decision Tree"]
tree_classifier = get_classifier(original_tree_model)

tree_feature_names = None
if hasattr(original_tree_model, "named_steps"):
    tree_prep = original_tree_model.named_steps.get("preprocessing")
    if tree_prep is not None:
        try:
            tree_feature_names = list(tree_prep.get_feature_names_out())
        except (AttributeError, ValueError):
            tree_feature_names = None

if tree_feature_names is not None and len(tree_feature_names) != tree_classifier.n_features_in_:
    tree_feature_names = None

tree_class_names = []
for c in tree_classifier.classes_:
    tree_class_names.append(str(c))

plt.figure(figsize=(20, 9))
plot_tree(
    tree_classifier,
    max_depth=3,
    feature_names=tree_feature_names,
    class_names=tree_class_names,
    filled=True,
    rounded=True,
    fontsize=8,
)
plt.title("Original Decision Tree - First 3 Levels")
plt.tight_layout()
plt.close()

print("Original tree criterion:", tree_classifier.criterion)
print("Original tree full depth:", tree_classifier.get_depth())
print("Original tree leaf count:", tree_classifier.get_n_leaves())

# Optional separate comparison models (Gini vs Entropy)
criterion_results = []
for criterion in ["gini", "entropy"]:
    experiment = clone(original_tree_model)
    experiment.named_steps["classifier"].set_params(criterion=criterion)
    training_rows = training_configs[best_dt_strategy]
    experiment_X = df.iloc[training_rows][selected_features]
    experiment_y = df.iloc[training_rows]["Severity"]
    experiment.fit(experiment_X, experiment_y)
    pred = experiment.predict(X_val)
    criterion_results.append({
        "Algorithm": "Decision Tree",
        "Criterion": criterion,
        "Accuracy": accuracy_score(y_val, pred),
        "Macro_F1": f1_score(y_val, pred, average="macro", zero_division=0),
        "Macro_Recall": recall_score(y_val, pred, average="macro", zero_division=0),
        "Max Depth": experiment.named_steps["classifier"].max_depth,
        "Min Samples Leaf": experiment.named_steps["classifier"].min_samples_leaf,
    })

criterion_comparison = pd.DataFrame(criterion_results)
print("GINI VS ENTROPY - EXPERIMENTAL MODELS")
display(criterion_comparison.round(4))
