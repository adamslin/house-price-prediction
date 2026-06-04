"""Verify the full ML pipeline runs without errors."""
import warnings

warnings.filterwarnings("ignore")

import os
import sys

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
os.makedirs("figures", exist_ok=True)

print("Loading data...")
df = fetch_california_housing(as_frame=True, data_home="data").frame.copy()
print("Shape:", df.shape)

df_dirty = df.copy()
n = len(df_dirty)
df_dirty.loc[np.random.choice(n, int(n * 0.05), replace=False), "MedInc"] = np.nan
df_dirty.loc[np.random.choice(n, int(n * 0.05), replace=False), "AveRooms"] = np.nan
feature_cols = [c for c in df_dirty.columns if c != "MedHouseVal"]
X_dirty = df_dirty[feature_cols].copy()
y = df_dirty["MedHouseVal"]
for col in ["AveRooms", "AveBedrms", "AveOccup", "Population"]:
    lo, hi = X_dirty[col].quantile(0.01), X_dirty[col].quantile(0.99)
    X_dirty[col] = X_dirty[col].clip(lo, hi)
X_clean = pd.DataFrame(
    SimpleImputer(strategy="median").fit_transform(X_dirty),
    columns=feature_cols,
)

print("Training...")
X_train, X_test, y_train, y_test = train_test_split(
    X_clean, y, test_size=0.2, random_state=RANDOM_STATE
)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

lr = LinearRegression().fit(X_train_scaled, y_train)
rf = RandomForestRegressor(
    n_estimators=100, random_state=RANDOM_STATE, n_jobs=1
).fit(X_train, y_train)

lr_rmse = np.sqrt(mean_squared_error(y_test, lr.predict(X_test_scaled)))
rf_rmse = np.sqrt(mean_squared_error(y_test, rf.predict(X_test)))
print(f"Linear Regression RMSE: {lr_rmse:.4f}")
print(f"Random Forest RMSE:     {rf_rmse:.4f}")
print(f"RF better than LR:      {rf_rmse < lr_rmse}")

import matplotlib.pyplot as plt

plt.figure(figsize=(7, 7))
plt.scatter(y_test, rf.predict(X_test), alpha=0.3, s=10)
lims = [y_test.min(), y_test.max()]
plt.plot(lims, lims, "r--", lw=2)
plt.savefig("figures/pred_vs_true.png", dpi=150)
plt.close()
print("Saved figures/pred_vs_true.png")
print("OK")
