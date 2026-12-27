HemaSense ML

A Machine Learning Approach to Anaemia Classification Using Haematological and Laboratory Data

Overview

HemaSense ML is a machine learning project focused on classifying anaemia using haematological parameters and related laboratory measurements.

The project explores both binary classification (anaemia vs. no anaemia) and multiclass classification across five diagnostic categories.

The goal is to investigate how machine learning models can identify patterns in laboratory data and support research into automated anaemia classification.

Diagnostic Categories

The multiclass model predicts five categories:

Label| Diagnostic Category
0| No anaemia
1| Haemoglobin-defined anaemia
2| Iron-deficiency anaemia
3| Folate-deficiency anaemia
4| Vitamin B12-deficiency anaemia

Project Workflow

- Data cleaning and preprocessing
- Exploratory data analysis
- Stratified train, validation and test splitting
- Data preprocessing using Scikit-learn pipelines
- Baseline model development
- XGBoost model development
- Hyperparameter optimisation using Optuna
- Model evaluation and threshold analysis
- Bootstrap confidence intervals
- Subgroup analysis
- SHAP-based model explainability
- Model persistence and inference testing

Models

Two XGBoost models were developed:

1. Binary classifier: Predicts whether anaemia is present.
2. Multiclass classifier: Predicts one of the five diagnostic categories.

The multiclass model was optimised using Optuna.

Test Results

Model| Accuracy| F1 Score
Tuned Multiclass XGBoost| 99.91%| 99.51%
Binary XGBoost| 100%| 100%

The multiclass F1 score represents macro F1, giving equal weight to each diagnostic category.

Explainability

SHAP was used to investigate the features contributing to the model's predictions.

The analysis identified laboratory measurements such as haemoglobin, TSD, vitamin B12, ferritin and folate among the important predictive features.

Repository Structure

HemaSense-ML/
├── notebook/
│   └── HemaSense_ML_Capstone.ipynb
├── models/
│   ├── hemasense_multiclass.joblib
│   ├── hemasense_binary.joblib
│   └── hemasense_metadata.joblib
├── results/
│   └── final_model_results.csv
├── README.md
├── requirements.txt
└── .gitignore

Installation

Clone the repository:

git clone YOUR_REPOSITORY_URL
cd HemaSense-ML

Install the required dependencies:

pip install -r requirements.txt

Loading a Trained Model

import joblib

model = joblib.load("models/hemasense_multiclass.joblib")

prediction = model.predict(input_data)
probabilities = model.predict_proba(input_data)

The input data must contain the same 24 features used during model training.

Dataset

The project uses the Anemia Disease Dataset associated with Serhat Hoca, obtained from Kaggle.

The dataset contains haematological and related laboratory measurements used for anaemia classification.

Limitations

- The models were developed and evaluated using a single dataset.
- Some predictor variables may have contributed to the original diagnostic labels, creating a potential target leakage concern.
- The dataset has an imbalanced distribution across diagnostic categories.
- Independent external validation has not been performed.
- High test performance does not establish clinical validity.

Disclaimer

HemaSense ML is an educational and research project. It is not a clinically validated diagnostic system and should not be used independently to make medical diagnoses or treatment decisions.

Future Work

- External validation using independent clinical datasets.
- Further investigation of the original diagnostic labelling criteria.
- Development of a user-friendly web application.
- Evaluation using prospectively collected clinical data.

---

Project: HemaSense-ML
Focus: Machine Learning | Healthcare AI | Anaemia Classification
