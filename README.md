# Customer Churn Prediction

An end-to-end machine learning application designed to estimate customer churn risk in the telecommunications industry.

## Project Objective

Identify customers who are more likely to discontinue their services using historical customer information and supervised machine learning.

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Streamlit
- Joblib
- Git and GitHub

## Dataset

IBM Telco Customer Churn dataset containing 7,043 customer records.

## Machine Learning Workflow

1. Dataset exploration
2. Data cleaning and preprocessing
3. Exploratory data analysis
4. Feature engineering
5. Model development
6. Cross-validation
7. Hyperparameter tuning
8. Model evaluation
9. Application development

## Model Comparison

| Model | Cross-validation ROC-AUC |
|---|---:|
| Original Logistic Regression | 0.846363 |
| Engineered Logistic Regression | 0.845954 |
| Random Forest | 0.845717 |

## Selected Model

Logistic Regression using 19 original customer features.

- C: 100
- Class weight: None
- Maximum iterations: 1000
- Five-fold stratified cross-validation

## Application Features

- Interactive customer information form
- Automated preprocessing
- Customer churn classification
- Estimated churn probability
- Model evaluation dashboard
- Input validation
- Reusable trained machine learning pipeline

## Installation

Clone the repository and open its root directory.

Create a Python virtual environment and install the required packages:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python -m streamlit run app.py
```

## Model Testing

```bash
python tests/test_model.py
```

The automated test requires the cleaned dataset in the data directory.

## Limitations

The model is trained on a historical example dataset. Its predictions are statistical estimates and have not been validated for future real-world customer behaviour. Performance may differ across customer populations.
