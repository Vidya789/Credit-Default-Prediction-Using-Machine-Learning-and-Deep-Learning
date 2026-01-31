# Credit Default Prediction using Machine Learning & Deep Learning

## Project Overview
This project focuses on predicting **credit default risk** using the **Home Credit Default Risk dataset**.  
It implements an **end-to-end data science pipeline**, covering data exploration, preprocessing, feature engineering, model development, explainability, deep learning experimentation, and real-time prediction.

The goal is to build a **robust, explainable, and deployable credit risk prediction system** that can assist financial institutions in identifying high-risk customers.

---

## Objectives
- Analyze customer demographic and financial data
- Handle missing values and class imbalance effectively
- Build and compare machine learning and deep learning models
- Optimize model performance using hyperparameter tuning
- Explain model predictions using SHAP
- Enable real-time customer-level default prediction

---

## Project Structure
├── data/
│ ├── application_train.csv
│ ├── application_train_eda.csv
├── notebooks/
│ ├── Notebook_1_EDA.ipynb
│ ├── Notebook_2_Preprocessing.ipynb
│ ├── Notebook_3_Baseline_Models.ipynb
│ ├── Notebook_4_Hyperparameter_Tuning.ipynb
│ ├── Notebook_5_Explainability_SHAP.ipynb
│ ├── Notebook_6_Deep_Learning.ipynb
│ ├── Notebook_7_Prediction.ipynb
│
├── models/
│ └── rf_default_model.pkl
│
├── reports/
│ └── MSc_Credit_Default_Prediction_Report.docx
│
│
└── README.md

---

## Notebook Summary

### Notebook 1 – Exploratory Data Analysis (EDA)
- Analyzed dataset structure and distributions
- Identified severe class imbalance in the target variable
- Observed structurally missing housing-related features
- Found relationships between age, credit burden, and default risk

---

### 🛠 Notebook 2 – Preprocessing & Feature Engineering
- Performed train-test split before preprocessing to avoid data leakage
- Engineered features:
  - Age (years)
  - Employment duration
  - Credit-to-income ratio
- Built a unified preprocessing pipeline with imputation and encoding

---

###  Notebook 3 – Baseline Models
Evaluated baseline models using **ROC-AUC**:

| Model               | ROC-AUC |
|---------------------|---------|
| Logistic Regression | 0.7487  |
| Random Forest       | 0.7328  |

Logistic Regression slightly outperformed Random Forest, highlighting the effectiveness of simpler models with proper preprocessing.

---

###  Notebook 4 – Hyperparameter Tuning
- Used **RandomizedSearchCV** for computational efficiency
- Tuned Random Forest hyperparameters within a pipeline
- Applied class weighting to address imbalance
- Achieved improved and more stable model performance

---

###  Notebook 5 – Model Explainability (SHAP)
- Applied SHAP for global and local explainability
- Identified key predictors:
  - External credit scores 
  - Age-related variables
  - Employment duration
- Improved transparency and regulatory interpretability

---

###  Notebook 6 – Deep Learning
- Trained a neural network for comparison
- Observed performance comparable to Random Forest
- Highlighted importance of scaling and regularization
- Concluded tree-based models remain preferable for interpretability

---

###  Notebook 7 – Real-Time Prediction
- Built a customer-level inference pipeline
- Input: `SK_ID_CURR`
- Output:
  - Default prediction (YES / NO)
  - Probability of default
- Demonstrates readiness for production deployment

---

## Evaluation Metric
- **ROC-AUC** (chosen due to class imbalance)
- Probability-based predictions for flexible decision thresholds

---

##  Technologies Used
- Python
- Pandas, NumPy
- Scikit-learn
- SHAP
- TensorFlow / Keras
- Joblib
- Jupyter Notebook

---

##  Key Learnings
- Proper preprocessing is critical for imbalanced datasets
- Simpler models can outperform complex ones with good feature handling
- Explainability is essential for financial applications
- Pipelines ensure reproducibility and deployment readiness

---

##  Future Enhancements
- Deploy model using FastAPI or Flask
- Build a Streamlit dashboard
- Add model monitoring and drift detection
- Implement cost-sensitive learning
- Explore advanced deep learning models for tabular data

---





