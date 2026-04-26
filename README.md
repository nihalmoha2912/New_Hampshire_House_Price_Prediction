# 🏡 New Hampshire House Price Prediction

A machine learning project to predict real estate listing prices in New Hampshire using property features. The analysis covers end-to-end steps — from exploratory data analysis (EDA) to model evaluation — comparing three regression models.

---

## 📁 Dataset

**File:** `new_hampshire_real_estate_2026.csv`

The dataset contains New Hampshire real estate listings with the following key features:

| Feature | Description |
|---|---|
| `listPrice` | Listing price (target variable) |
| `sqft` | Square footage of the property |
| `type` | Property type (single family, condo, townhome, etc.) |
| `beds` | Number of bedrooms |
| `baths` | Number of bathrooms |
| `baths_full` | Number of full bathrooms |
| `stories` | Number of stories |
| `garage` | Garage capacity |

---

## 📌 Project Workflow

### 1. Exploratory Data Analysis (EDA)
- Loaded and inspected the dataset
- Dropped irrelevant columns (`sub_type`, `text`, `baths_full_calc`)
- Handled missing values — median imputation for numeric columns, mode-based for categoricals
- Removed duplicate rows
- Applied **quantile-based outlier removal** (15th–85th percentile IQR method)
- Visualized distributions (`listPrice`, `sqft`) and relationships between features and price

### 2. Feature Engineering & Preprocessing
- **One-Hot Encoding** for the `type` categorical column
- **Log transformation** on `listPrice` to normalize the skewed target distribution
- **RobustScaler** applied to all features before model training

### 3. Model Development
Three regression models were trained and evaluated:

| Model | Notes |
|---|---|
| Linear Regression | Baseline model |
| Random Forest Regressor | Ensemble model; used for feature importance |
| XGBoost Regressor | Gradient boosting model |

All predictions were inverse-transformed (`np.exp`) back to dollar values for interpretability.

### 4. Model Evaluation
Models were evaluated on the test set using:
- **MAE** (Mean Absolute Error)
- **MSE** (Mean Squared Error)
- **RMSE** (Root Mean Squared Error)
- **R² Score**

### 5. Feature Importance
Feature importances were extracted from the Random Forest model and visualized to identify which property attributes drive listing price the most.

---

## 🛠️ Tech Stack

- **Python 3.x**
- `pandas`, `numpy` — data manipulation
- `matplotlib`, `seaborn` — visualization
- `scikit-learn` — preprocessing, model training, and evaluation
- `xgboost` — gradient boosting model

---

## 🚀 Getting Started

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/nh-house-price-prediction.git
   cd nh-house-price-prediction
   ```

2. **Install dependencies**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn xgboost
   ```

3. **Add the dataset**
   Place `new_hampshire_real_estate_2026.csv` in the project directory and update the file path in the notebook:
   ```python
   df = pd.read_csv("new_hampshire_real_estate_2026.csv")
   ```

4. **Run the notebook**
   ```bash
   jupyter notebook house_price_newhampshire.ipynb
   ```

---

## 📊 Results

| Model | MAE ($) | RMSE ($) | R² |
|---|---|---|---|
| Linear Regression | — | — | — |
| Random Forest | ~175,477 | ~282,684 | ~0.414 |
| XGBoost | ~173,899 | ~284,236 | ~0.407 |

> Results are computed on dollar-scale predictions after inverse log transformation.

---

## 📄 License

This project is for educational purposes.
