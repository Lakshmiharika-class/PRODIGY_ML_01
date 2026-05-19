"""
================================================================
  PRODIGY INFOTECH - ML Task 01
  House Price Prediction (Linear Regression)
================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

# ── 1. Load Dataset ───────────────────────────────────────────
df = pd.read_csv("train.csv")

# ── 2. Feature Selection ──────────────────────────────────────
features = ['GrLivArea', 'BedroomAbvGr', 'FullBath']
target = 'SalePrice'

data = df[features + [target]]

# ── 3. Missing Values ─────────────────────────────────────────
print("\n--- Missing Values in Selected Columns ---")
print(data[features + [target]].isnull().sum().to_string())
data = data.dropna()
print("✅ Missing values handled.")

# ── 4. Remove Outliers (IQR method on GrLivArea) ──────────────
Q1 = data['GrLivArea'].quantile(0.25)
Q3 = data['GrLivArea'].quantile(0.75)
IQR = Q3 - Q1
data = data[~((data['GrLivArea'] < (Q1 - 1.5 * IQR)) |
              (data['GrLivArea'] > (Q3 + 1.5 * IQR)))]
print(f"✅ Outliers removed. Remaining rows: {len(data)}")

# ── 5. Prepare X and y ────────────────────────────────────────
X = data[features]
y = data[target]

print(f"\n✅ Features (X) shape: {X.shape}")
print(f"   Target  (y) shape: {y.shape}")

# ── 6. Train / Test Split ─────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\n✅ Train size: {len(X_train)} samples")
print(f"   Test  size: {len(X_test)} samples")

# ── 7. Feature Scaling ────────────────────────────────────────
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)
print("✅ Feature scaling done.")

# ── 8. Train Model ────────────────────────────────────────────
model = LinearRegression()
model.fit(X_train_sc, y_train)
print("\n✅ Model trained successfully!")

# ── 9. Coefficients ───────────────────────────────────────────
print("\n--- Model Coefficients ---")
for feat, coef in zip(features, model.coef_):
    print(f"   {feat:<18}: {coef:>12,.2f}")
print(f"   {'Intercept':<18}: {model.intercept_:>12,.2f}")

# ── 10. Evaluate ──────────────────────────────────────────────
y_pred = model.predict(X_test_sc)

mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)

print("\n" + "=" * 50)
print("  MODEL EVALUATION RESULTS")
print("=" * 50)
print(f"  MAE  (Mean Absolute Error)  : $ {mae:>12,.2f}")
print(f"  RMSE (Root Mean Sq. Error)  : $ {rmse:>12,.2f}")
print(f"  R²   (Accuracy Score)       :   {r2:>10.4f}  ({r2*100:.2f}%)")
print("=" * 50)
print()
print("  How to read these:")
print("  - MAE  → On average, our prediction is off by this amount ($)")
print("  - RMSE → Similar to MAE but penalizes large errors more")
print("  - R²   → Closer to 1.0 means better accuracy (e.g. 0.75 = 75% accuracy)")

# ── 11. Visualizations ────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(
    "Task-01: House Price Prediction - Linear Regression\nProdigy Infotech ML Internship",
    fontsize=13, fontweight='bold'
)

# Plot 1: Actual vs Predicted
ax = axes[0, 0]
ax.scatter(y_test, y_pred, alpha=0.5, color='steelblue', edgecolors='none')
min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())
ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
ax.set_xlabel("Actual Price ($)")
ax.set_ylabel("Predicted Price ($)")
ax.set_title("Actual vs Predicted Prices")
ax.legend()
ax.grid(True, linestyle='--', alpha=0.4)

# Plot 2: Residual Plot
residuals = y_test.values - y_pred
ax = axes[0, 1]
ax.scatter(y_pred, residuals, alpha=0.5, color='salmon', edgecolors='none')
ax.axhline(0, color='black', linestyle='--', lw=1.5)
ax.set_xlabel("Predicted Price ($)")
ax.set_ylabel("Residuals (Error) ($)")
ax.set_title("Residual Plot\n(Should be random around 0)")
ax.grid(True, linestyle='--', alpha=0.4)

# Plot 3: Square Footage vs Sale Price
ax = axes[1, 0]
ax.scatter(data['GrLivArea'], data['SalePrice'],
           alpha=0.3, color='mediumseagreen', edgecolors='none')
ax.set_xlabel("Square Footage (GrLivArea)")
ax.set_ylabel("Sale Price ($)")
ax.set_title("Square Footage vs Sale Price")
ax.grid(True, linestyle='--', alpha=0.4)

# Plot 4: Feature Importance
ax = axes[1, 1]
coef_series = pd.Series(model.coef_, index=features).sort_values()
colors = ['coral' if c < 0 else 'steelblue' for c in coef_series]
bars = ax.barh(coef_series.index, coef_series.values, color=colors, edgecolor='none')
ax.axvline(0, color='black', lw=0.8)
ax.set_xlabel("Coefficient Value")
ax.set_title("Feature Importance\n(How much each feature affects price)")
for bar, val in zip(bars, coef_series.values):
    offset = 800 if val >= 0 else -800
    ha = 'left' if val >= 0 else 'right'
    ax.text(val + offset, bar.get_y() + bar.get_height() / 2,
            f'{val:,.0f}', va='center', ha=ha, fontsize=9)
ax.grid(True, linestyle='--', alpha=0.4, axis='x')

plt.tight_layout()
plt.savefig("task01_results.png", dpi=150, bbox_inches='tight')
print("\n✅ Visualization saved as 'task01_results.png'")
plt.show()
