# San Francisco / California House Price Prediction

A teaching project for classic machine learning: predict California house prices with Python, Pandas, Scikit-Learn, and Matplotlib.

## Features

- Load the sklearn California housing dataset (`fetch_california_housing`)
- Clean dirty data and impute missing values with Pandas
- Train linear regression and random forest models
- Compute RMSE, MAE, and R² on the test set
- Plot predicted vs actual house prices

## Requirements

- Python 3.9+

## Quick start

```bash
cd ~/house-price-prediction
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Optional: build a local data cache when offline (project includes data/cal_housing_py3.pkz)
# python scripts/build_cal_housing_pkz.py

jupyter notebook house_price_prediction.ipynb
```

Or run the notebook headless from the project directory:

```bash
source .venv/bin/activate
jupyter nbconvert --to notebook --execute house_price_prediction.ipynb
```

## Project structure

```
house-price-prediction/
├── house_price_prediction.ipynb  # Main notebook (full pipeline)
├── requirements.txt
├── README.md
├── figures/                        # Exported plots
└── .venv/                          # Virtual environment (created locally)
```

## Dataset

The California housing dataset has 20,640 samples and 8 features:

| Feature | Description |
|---------|-------------|
| MedInc | Median income in the block group |
| HouseAge | Median house age in the block group |
| AveRooms | Average number of rooms |
| AveBedrms | Average number of bedrooms |
| Population | Block group population |
| AveOccup | Average household size |
| Latitude / Longitude | Location (latitude and longitude) |

The target `MedHouseVal` is the median house value in units of **$100,000**.
