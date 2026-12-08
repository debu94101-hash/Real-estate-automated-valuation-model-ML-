# Real-estate-automated-valuation-model-ML-
# 🏡 ESTATEIQ – AI-Powered Real Estate Valuation Model

**EstateIQ** is a Machine Learning-based Real Estate Automated Valuation Model (AVM) that predicts residential property prices using property characteristics and historical housing data.

The project also uses Explainable AI (XAI) techniques to understand which features influence the predicted property price.

## 🎯 Project Objectives

- Predict residential property sale prices using Machine Learning.
- Compare different regression algorithms.
- Evaluate model performance using MAE, RMSE and R².
- Explain predictions using SHAP and Partial Dependence Plots (PDP).
- Provide an interactive prediction interface using Streamlit.

## 📊 Dataset

- **Dataset:** Ames Housing Dataset
- **Location:** Ames, Iowa, USA
- **Records:** 1,460 properties
- **Target Variable:** SalePrice
- **Train-Test Split:** 80:20

## 🧠 Algorithms Used

1. Linear Regression
2. Gradient Boosting Regressor
3. LightGBM Regressor
4. RandomizedSearchCV for hyperparameter tuning

### Explainable AI Techniques

- **SHAP:** Explains the contribution of individual features to predictions.
- **PDP:** Shows how changes in a feature affect average model predictions.

## 📈 Model Performance

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Linear Regression | 18,361.87 | 29,447.30 | 0.8869 |
| Gradient Boosting | 16,841.55 | 26,826.10 | 0.9062 |
| Original LightGBM | 16,155.69 | 27,870.84 | 0.8987 |
| Optimized LightGBM | 16,427.24 | 28,819.70 | 0.8917 |

## ⚙️ Technology Stack

- Python
- Pandas & NumPy
- Scikit-learn
- LightGBM
- SHAP
- Matplotlib
- Jupyter Notebook
- Streamlit
- Joblib

## 💻 Application Features

- Property details input
- Automated property price prediction
- Neighborhood median price comparison
- SHAP-based prediction
