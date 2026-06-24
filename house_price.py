"""
House Price Prediction using Linear Regression
================================================
Predicts house prices based on square footage (GrLivArea),
number of bedrooms (BedroomAbvGr), and number of bathrooms
(FullBath + HalfBath).

Dataset: Ames Housing Dataset (Kaggle)
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import os

# ─── Configuration ────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
TRAIN_CSV = os.path.join(DATA_DIR, "train.csv")
TEST_CSV = os.path.join(DATA_DIR, "test.csv")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
RANDOM_STATE = 42

# Features used for prediction
FEATURE_COLS = ["GrLivArea", "BedroomAbvGr", "FullBath", "HalfBath"]
TARGET_COL = "SalePrice"


def load_data():
    """Load and return training and test datasets."""
    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)
    print(f"Training set: {train_df.shape[0]} rows, {train_df.shape[1]} columns")
    print(f"Test set:     {test_df.shape[0]} rows, {test_df.shape[1]} columns")
    return train_df, test_df


def explore_data(df):
    """Print exploratory statistics for the selected features and target."""
    print("\n" + "=" * 60)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    cols_to_explore = FEATURE_COLS + [TARGET_COL]
    print(f"\nDescriptive statistics for selected features:\n")
    print(df[cols_to_explore].describe().round(2).to_string())

    print(f"\nMissing values:")
    missing = df[cols_to_explore].isnull().sum()
    print(missing[missing > 0].to_string() if missing.sum() > 0 else "  None")

    print(f"\nCorrelation with {TARGET_COL}:")
    for col in FEATURE_COLS:
        corr = df[col].corr(df[TARGET_COL])
        print(f"  {col:20s} : {corr:+.4f}")


def create_total_bathrooms(df):
    """
    Engineer a 'TotalBathrooms' feature combining full and half baths.
    Half baths count as 0.5.
    """
    df = df.copy()
    df["TotalBathrooms"] = df["FullBath"] + 0.5 * df["HalfBath"]
    return df


def preprocess(train_df, test_df):
    """
    Preprocess data:
      1. Engineer TotalBathrooms feature
      2. Select final feature columns
      3. Handle missing values
      4. Split training data into train/validation
      5. Scale features
    """
    # Feature engineering
    train_df = create_total_bathrooms(train_df)
    test_df = create_total_bathrooms(test_df)

    # Final features for the model
    model_features = ["GrLivArea", "BedroomAbvGr", "TotalBathrooms"]

    X = train_df[model_features].copy()
    y = train_df[TARGET_COL].copy()
    X_test = test_df[model_features].copy()

    # Fill any missing values with the median
    for col in model_features:
        median_val = X[col].median()
        X[col] = X[col].fillna(median_val)
        X_test[col] = X_test[col].fillna(median_val)

    # Split into train and validation sets
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    print(f"\nTrain split: {X_train.shape[0]} samples")
    print(f"Val split:   {X_val.shape[0]} samples")
    print(f"Test set:    {X_test.shape[0]} samples")
    print(f"Features:    {model_features}")

    return (
        X_train, X_train_scaled,
        X_val, X_val_scaled,
        y_train, y_val,
        X_test, X_test_scaled,
        scaler, model_features, test_df
    )


def train_model(X_train_scaled, y_train, feature_names):
    """Train a Linear Regression model and print coefficients."""
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    print("\n" + "=" * 60)
    print("MODEL COEFFICIENTS (scaled features)")
    print("=" * 60)
    for name, coef in zip(feature_names, model.coef_):
        print(f"  {name:20s}: {coef:>12,.2f}")
    print(f"  {'Intercept':20s}: {model.intercept_:>12,.2f}")

    return model


def evaluate_model(model, X_val_scaled, y_val):
    """Evaluate the model on the validation set and print metrics."""
    y_pred = model.predict(X_val_scaled)

    rmse = np.sqrt(mean_squared_error(y_val, y_pred))
    mae = mean_absolute_error(y_val, y_pred)
    r2 = r2_score(y_val, y_pred)
    mape = np.mean(np.abs((y_val - y_pred) / y_val)) * 100

    print("\n" + "=" * 60)
    print("VALIDATION METRICS")
    print("=" * 60)
    print(f"  R² Score:                   {r2:.4f}")
    print(f"  Root Mean Squared Error:    ${rmse:,.2f}")
    print(f"  Mean Absolute Error:        ${mae:,.2f}")
    print(f"  Mean Abs Percentage Error:  {mape:.2f}%")

    return y_pred


def plot_results(y_val, y_pred, X_train, y_train, model_features, output_dir):
    """Generate and save visualisation charts."""
    os.makedirs(output_dir, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="muted")

    # ── 1. Actual vs Predicted scatter ────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(y_val, y_pred, alpha=0.5, edgecolors="k", linewidths=0.3, s=40)
    lims = [
        min(y_val.min(), y_pred.min()) - 10_000,
        max(y_val.max(), y_pred.max()) + 10_000,
    ]
    ax.plot(lims, lims, "r--", lw=1.5, label="Perfect prediction")
    ax.set_xlabel("Actual Sale Price ($)", fontsize=12)
    ax.set_ylabel("Predicted Sale Price ($)", fontsize=12)
    ax.set_title("Actual vs Predicted House Prices", fontsize=14, weight="bold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "actual_vs_predicted.png"), dpi=150)
    plt.close(fig)

    # ── 2. Residual distribution ──────────────────────────────────────────────
    residuals = y_val.values - y_pred
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(residuals, bins=40, edgecolor="k", alpha=0.7, color="steelblue")
    ax.axvline(0, color="red", linestyle="--", linewidth=1.5)
    ax.set_xlabel("Residual ($)", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    ax.set_title("Distribution of Residuals", fontsize=14, weight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "residuals_distribution.png"), dpi=150)
    plt.close(fig)

    # ── 3. Feature vs Price scatter plots ─────────────────────────────────────
    fig, axes = plt.subplots(1, len(model_features), figsize=(6 * len(model_features), 5))
    for i, col in enumerate(model_features):
        axes[i].scatter(X_train[col], y_train, alpha=0.3, s=15)
        axes[i].set_xlabel(col, fontsize=11)
        axes[i].set_ylabel("Sale Price ($)" if i == 0 else "", fontsize=11)
        axes[i].set_title(f"{col} vs Sale Price", fontsize=12, weight="bold")
    fig.suptitle("Feature Relationships with Sale Price", fontsize=14, weight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "feature_vs_price.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ── 4. Correlation heatmap ────────────────────────────────────────────────
    corr_cols = model_features + ["SalePrice"]
    # Need to build a combined df for this
    corr_df = pd.concat([X_train, y_train], axis=1)
    corr_df.columns = list(model_features) + ["SalePrice"]
    corr_matrix = corr_df.corr()

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm",
                square=True, linewidths=0.5, ax=ax)
    ax.set_title("Feature Correlation Heatmap", fontsize=14, weight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "correlation_heatmap.png"), dpi=150)
    plt.close(fig)

    print(f"\nPlots saved to: {output_dir}/")


def generate_predictions(model, X_test_scaled, test_df, output_dir):
    """Generate predictions on the test set and save to CSV."""
    os.makedirs(output_dir, exist_ok=True)
    predictions = model.predict(X_test_scaled)
    # Clip negative predictions to 0
    predictions = np.maximum(predictions, 0)

    submission = pd.DataFrame({
        "Id": test_df["Id"],
        "SalePrice": predictions.round(2)
    })
    output_path = os.path.join(output_dir, "submission.csv")
    submission.to_csv(output_path, index=False)
    print(f"\nTest predictions saved to: {output_path}")
    print(f"  Predictions range: ${predictions.min():,.2f} - ${predictions.max():,.2f}")
    print(f"  Mean prediction:   ${predictions.mean():,.2f}")

    return submission


def main():
    print("=" * 60)
    print("  HOUSE PRICE PREDICTION - LINEAR REGRESSION")
    print("=" * 60)

    # 1. Load data
    train_df, test_df = load_data()

    # 2. Explore data
    explore_data(train_df)

    # 3. Preprocess
    (X_train, X_train_scaled,
     X_val, X_val_scaled,
     y_train, y_val,
     X_test, X_test_scaled,
     scaler, model_features, test_df) = preprocess(train_df, test_df)

    # 4. Train model
    model = train_model(X_train_scaled, y_train, model_features)

    # 5. Evaluate
    y_pred = evaluate_model(model, X_val_scaled, y_val)

    # 6. Visualisations
    plot_results(y_val, y_pred, X_train, y_train, model_features, OUTPUT_DIR)

    # 7. Generate test predictions
    generate_predictions(model, X_test_scaled, test_df, OUTPUT_DIR)

    print("\n" + "=" * 60)
    print("  DONE")
    print("=" * 60)


if __name__ == "__main__":
    main()
