# House Price Prediction using Linear Regression

A machine learning project that predicts house prices based on **square footage**, **number of bedrooms**, and **number of bathrooms** using a Linear Regression model trained on the [Ames Housing Dataset](https://www.kaggle.com/c/house-prices-advanced-regression-techniques).

---

## Project Structure

```
HousePricePrediction/
├── data/
│   ├── train.csv              # Training dataset (1460 samples, 81 features)
│   └── test.csv               # Test dataset (1459 samples, 80 features)
├── output/                    # Generated after running the script
│   ├── actual_vs_predicted.png
│   ├── residuals_distribution.png
│   ├── feature_vs_price.png
│   ├── correlation_heatmap.png
│   └── submission.csv         # Predictions on the test set
├── house_price.py             # Main script
├── requirements.txt           # Python dependencies
└── README.md
```

---

## Features Used

| Feature | Column in Dataset | Description |
|---------|-------------------|-------------|
| Square Footage | `GrLivArea` | Above-ground living area in square feet |
| Bedrooms | `BedroomAbvGr` | Number of bedrooms above ground |
| Bathrooms | `FullBath` + `HalfBath` | Combined into `TotalBathrooms` (half baths count as 0.5) |

---

## Prerequisites

- **Python 3.8+** (tested with Python 3.11)
- **pip** (Python package manager)

---

## Installation & Setup

1. **Clone or download** the project to your local machine.

2. **Open a terminal** in the project directory:
   ```bash
   cd C:\Users\User\OneDrive\Desktop\HousePricePrediction
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## How to Run

### Option 1: Terminal
```bash
python house_price.py
```

### Option 2: VS Code
1. Open the project folder in VS Code (**File → Open Folder**)
2. Open `house_price.py`
3. Press **Ctrl+Shift+P** → select **"Python: Select Interpreter"** → choose Python 3.11
4. Click the **▶ Run** button in the top-right corner

---

## Expected Output

### Console Output
```
============================================================
  HOUSE PRICE PREDICTION - LINEAR REGRESSION
============================================================
Training set: 1460 rows, 81 columns
Test set:     1459 rows, 80 columns

============================================================
EXPLORATORY DATA ANALYSIS
============================================================

Descriptive statistics for selected features:

       GrLivArea  BedroomAbvGr  FullBath  HalfBath  SalePrice
count    1460.00       1460.00   1460.00   1460.00     1460.0
mean     1515.46          2.87      1.57      0.38   180921.2
std       525.48          0.82      0.55      0.50    79442.5
...

============================================================
MODEL COEFFICIENTS (scaled features)
============================================================
  GrLivArea           :    52,754.68
  BedroomAbvGr        :   -21,436.61
  TotalBathrooms      :    17,063.22
  Intercept           :   181,441.54

============================================================
VALIDATION METRICS
============================================================
  R² Score:                   0.6286
  Root Mean Squared Error:    $53,371.56
  Mean Absolute Error:        $36,569.64
  Mean Abs Percentage Error:  22.96%
```

### Generated Files (in `output/`)

| File | Description |
|------|-------------|
| `actual_vs_predicted.png` | Scatter plot comparing actual vs predicted prices |
| `residuals_distribution.png` | Histogram of prediction residuals |
| `feature_vs_price.png` | Scatter plots of each feature vs sale price |
| `correlation_heatmap.png` | Heatmap showing feature correlations |
| `submission.csv` | Predicted prices for the test dataset |

---

## Model Performance

| Metric | Value |
|--------|-------|
| R² Score | 0.6286 |
| Root Mean Squared Error (RMSE) | $53,371.56 |
| Mean Absolute Error (MAE) | $36,569.64 |
| Mean Absolute Percentage Error (MAPE) | 22.96% |

---

## How It Works

1. **Data Loading** — Reads `train.csv` and `test.csv` from the `data/` folder.
2. **Exploratory Data Analysis** — Prints descriptive statistics, missing value counts, and feature correlations with price.
3. **Feature Engineering** — Combines `FullBath` and `HalfBath` into a single `TotalBathrooms` feature (half baths count as 0.5).
4. **Preprocessing** — Fills missing values with median, splits training data into 80/20 train/validation sets, and applies `StandardScaler` for feature scaling.
5. **Model Training** — Fits a `LinearRegression` model from scikit-learn.
6. **Evaluation** — Computes R², RMSE, MAE, and MAPE on the validation set.
7. **Visualization** — Generates 4 diagnostic plots saved to `output/`.
8. **Prediction** — Generates predictions on the test set and saves to `output/submission.csv`.

---

## Key Insights

- **GrLivArea** (square footage) is the strongest predictor with a correlation of **+0.71** with sale price.
- **BedroomAbvGr** has a **negative coefficient** in the model — more bedrooms within the same square footage implies smaller rooms, which tends to lower value.
- **TotalBathrooms** has a positive effect on price, with a correlation of **+0.59**.
- The model explains ~63% of the variance in house prices using just these 3 features.

---

## Dependencies

| Package | Purpose |
|---------|---------|
| pandas | Data loading and manipulation |
| numpy | Numerical operations |
| scikit-learn | Linear Regression model, train/test split, metrics, scaling |
| matplotlib | Plot generation |
| seaborn | Enhanced statistical visualizations |

---

## Dataset

The project uses the **Ames Housing Dataset** from the Kaggle competition [House Prices: Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques).

- **Training set**: 1460 houses with 80 features + sale price
- **Test set**: 1459 houses with 80 features (no sale price)

---

## License

This project is for educational purposes.
