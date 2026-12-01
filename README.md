# Disease Prediction Using Machine Learning

A machine learning application that predicts the likelihood of three diseases using structured medical datasets.

## Diseases Covered

- Heart Disease
- Diabetes
- Breast Cancer

## Technologies

Python, Streamlit, Pandas, NumPy, Scikit-learn, XGBoost, Matplotlib and Seaborn.

## Machine Learning Algorithms

The primary Heart Disease module compares:

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)
- XGBoost

**Selected Model:** Logistic Regression

## Heart Disease Model Performance

The model uses the UCI Cleveland Heart Disease dataset (303 records, 13 features).

| Metric | Result |
|---|---:|
| Accuracy | 88.52% |
| Precision | 83.87% |
| Recall | 92.86% |
| F1-score | 0.8814 |
| ROC-AUC | 0.9665 |

The final model is selected using five-fold stratified cross-validation.

## Installation

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd CodeAlpha_DiseasePrediction
python -m venv .venv
```

Activate the environment in Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies and run:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```
