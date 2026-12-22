# House Price Prediction

A regression-based machine learning project built with **Python**, **NumPy**, and **Pandas** (no heavy ML framework dependencies). Performs full Exploratory Data Analysis (EDA), missing value imputation, one-hot encoding, z-score feature scaling, and trains Ridge Linear Regression via both the Normal Equation and Batch Gradient Descent.

## Features
- **EDA Summary**: Reports shape, missing values, descriptive statistics, target correlations, and categorical counts.
- **Leak-Free Preprocessing**: Imputation (median/mode), one-hot encoding, and feature scaling fitted strictly on training data.
- **Model Training From Scratch**: Closed-form Ridge regression and Gradient Descent implemented in NumPy.
- **CLI Prediction Script**: Estimate prices for custom property configurations.

## Project Structure
```text
house-price-prediction/
├── data/
│   └── housing.csv         # Sample housing dataset (includes missing values for preprocessing)
├── src/
│   ├── preprocess.py       # EDA, imputation, encoding, scaling
│   ├── train.py            # Train/test split, regression training, evaluation
│   └── predict.py          # Command-line inference tool
├── models/                 # Saved model artifacts (generated on training)
└── requirements.txt
```

## Setup & Usage
```bash
pip install -r requirements.txt
python src/train.py
python src/predict.py --area 1350 --bedrooms 3 --bathrooms 2 --age 4 --parking 1 --location Vashi --furnishing Furnished
```
