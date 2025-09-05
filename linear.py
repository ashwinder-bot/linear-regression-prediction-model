# ==========================
# Linear Regression Example
# ==========================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import statsmodels.api as sm

# ==========================
# 1. Load Dataset
# ==========================
df = pd.read_csv("height-weight.csv")
print("First 5 rows:\n", df.head())

# ==========================
# 2. Explore Data
# ==========================
plt.scatter(df["Weight"], df["Height"], color="blue")
plt.xlabel("Weight")
plt.ylabel("Height")
plt.title("Scatter Plot: Height vs Weight")
plt.show()

print("\nCorrelation Matrix:\n", df.corr())

sns.pairplot(df)
plt.show()

# ==========================
# 3. Features and Target
# ==========================
X = df[["Weight"]]   # Independent variable (2D)
y = df["Height"]     # Dependent variable (1D)

# ==========================
# 4. Train-Test Split
# ==========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# ==========================
# 5. Standardization
# ==========================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)   # ✅ only transform test set

# ==========================
# 6. Train Linear Regression
# ==========================
regression = LinearRegression(n_jobs=-1)
regression.fit(X_train_scaled, y_train)

print("\nCoefficient (Slope):", regression.coef_)
print("Intercept:", regression.intercept_)

# ==========================
# 7. Plot Regression Line (Train Data)
# ==========================
plt.scatter(X_train, y_train, color="blue", label="Training Data")

# Generate a smooth line across original weight range
X_range = np.linspace(X["Weight"].min(), X["Weight"].max(), 100).reshape(-1, 1)
X_range_scaled = scaler.transform(X_range)
y_pred_line = regression.predict(X_range_scaled)

plt.plot(X_range, y_pred_line, color="red", linewidth=2, label="Best Fit Line")
plt.xlabel("Weight")
plt.ylabel("Height")
plt.title("Linear Regression: Height vs Weight")
plt.legend()
plt.show()

# ==========================
# 8. Prediction on Test Data
# ==========================
y_pred = regression.predict(X_test_scaled)

# ==========================
# 9. Performance Metrics
# ==========================
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nPerformance Metrics:")
print("MSE:", mse)
print("MAE:", mae)
print("RMSE:", rmse)
print("R² Score:", r2)

# Adjusted R²
adjusted_r2 = 1 - (1 - r2) * (len(y_test) - 1) / (len(y_test) - X_test.shape[1] - 1)
print("Adjusted R²:", adjusted_r2)

# ==========================
# 10. Statsmodels OLS
# ==========================
X_train_sm = sm.add_constant(X_train_scaled)  # add intercept manually
model = sm.OLS(y_train, X_train_sm).fit()
print("\nOLS Summary:\n", model.summary())

# ==========================
# 11. Actual vs Predicted Plot
# ==========================
plt.scatter(y_test, y_pred, color="purple")
plt.xlabel("Actual Heights")
plt.ylabel("Predicted Heights")
plt.title("Actual vs Predicted Heights (Test Set)")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")  # 45° line
plt.show()

# ==========================
# 12. Prediction for New Data (Fixed)
# ==========================
# Example: multiple new weights
new_weights = pd.DataFrame([[50], [60], [72], [85]], columns=["Weight"])

# Scale them with the same StandardScaler
new_weights_scaled = scaler.transform(new_weights)

# Predict heights
predicted_heights = regression.predict(new_weights_scaled)

# Show results
print("\nPredictions for New Data:")
for w, h in zip(new_weights["Weight"], predicted_heights):
    print(f"Predicted Height for Weight={w} kg: {h:.2f} cm")
