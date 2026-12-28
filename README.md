
# HemaSense ML

**Machine Learning for Anaemia Classification Using Haematological and Laboratory Data**

## Overview

HemaSense ML is a machine learning project that explores the classification of anaemia using haematological parameters and related laboratory measurements.

The project investigates two classification tasks:

- **Binary classification:** Identifying whether anaemia is present or absent.
- **Multiclass classification:** Classifying observations into five diagnostic categories.

The project covers data preprocessing, exploratory data analysis, model development, hyperparameter optimisation, model evaluation, explainability, and model persistence.

The trained models are also saved for future integration into a standalone application.

## Dataset

The project uses the Anemia Disease Dataset, originally obtained from the Faculty of Medicine, Tokat Gaziosmanpaşa University, Turkey.

The original dataset contains laboratory results from 15,300 patients collected between 2013 and 2018. It includes 24 input features and five diagnostic categories.

The original study excluded pregnant women, children, and patients with cancer. Records containing missing values or measurements outside the specified reference ranges were also removed during the original data preparation.

For this project, 88 duplicate records were removed, leaving 15,212 observations for analysis.

**Dataset:** [Anemia Disease Dataset - Kaggle](https://www.kaggle.com/datasets/serhathoca/anemia-disease)

### Diagnostic Categories

| Label | Diagnostic Category | Original Records |
|---:|---|---:|
| 0 | No anaemia | 9,747 |
| 1 | Haemoglobin-defined anaemia | 1,019 |
| 2 | Iron-deficiency anaemia | 4,182 |
| 3 | Folate-deficiency anaemia | 153 |
| 4 | Vitamin B12-deficiency anaemia | 199 |

### Input Features

The dataset contains 24 input features grouped into the following categories.

**Red Blood Cell and Haemoglobin Parameters**

| Feature | Description |
|---|---|
| RBC | Red Blood Cell count |
| HGB | Haemoglobin concentration |
| HCT | Haematocrit |
| MCV | Mean Corpuscular Volume |
| MCH | Mean Corpuscular Haemoglobin |
| MCHC | Mean Corpuscular Haemoglobin Concentration |
| RDW | Red Cell Distribution Width |
| GENDER | Encoded gender information |

**White Blood Cell Parameters**

| Feature | Description |
|---|---|
| WBC | Total White Blood Cell count |
| NE# | Absolute neutrophil count |
| LY# | Absolute lymphocyte count |
| MO# | Absolute monocyte count |
| EO# | Absolute eosinophil count |
| BA# | Absolute basophil count |

**Platelet Parameters**

| Feature | Description |
|---|---|
| PLT | Platelet count |
| MPV | Mean Platelet Volume |
| PDW | Platelet Distribution Width |
| PCT | Plateletcrit |

**Iron and Vitamin-Related Parameters**

| Feature | Description |
|---|---|
| FERRITTE | Ferritin measurement |
| FOLATE | Folate measurement |
| B12 | Vitamin B12 measurement |
| SD | Serum iron measurement |
| TSD | Total serum iron measurement, according to the dataset terminology |
| SDTSD | Transferrin saturation-related feature |

The original dataset describes SDTSD as a ratio derived from serum iron and total serum iron.

### Target Variables

The dataset includes five target columns:

- `All_Class`
- `HGB_Anemia_Class`
- `Iron_anemia_Class`
- `Folate_anemia_class`
- `B12_Anemia_class`

`All_Class` is used for multiclass classification. A separate binary target is created by grouping all anaemia categories into one class and no anaemia into another.

## Methodology

The project follows a structured machine learning workflow.

- Data loading and inspection
- Duplicate removal and data cleaning
- Exploratory data analysis
- Feature and target separation
- Stratified train, validation, and test splitting
- Data preprocessing using Scikit-learn pipelines
- Baseline model development
- XGBoost model development
- Hyperparameter optimisation using Optuna
- Feature importance analysis
- Ablation analysis
- Classification threshold evaluation
- Model evaluation using multiple performance metrics
- Bootstrap confidence intervals
- Subgroup analysis
- SHAP-based explainability
- Model saving and inference testing

The dataset was divided into training, validation, and test sets using a stratified split:

- Training: 70%
- Validation: 15%
- Testing: 15%

The test set was kept separate during model development and used for final evaluation.

## Models

Two XGBoost classification models were developed.

**Binary XGBoost**

Predicts whether an observation belongs to the no-anaemia or anaemia category.

**Multiclass XGBoost**

Predicts one of the five diagnostic categories.

Optuna was used to optimise the hyperparameters of the multiclass XGBoost model using validation macro F1-score.

## Model Performance

The final models were evaluated using the held-out test dataset.

| Model | Accuracy | F1 Score |
|---|---:|---:|
| Tuned Multiclass XGBoost | 99.91% | 99.51% |
| Binary XGBoost | 100.00% | 100.00% |

The multiclass F1 score represents macro F1, which gives equal importance to each diagnostic category.

Additional evaluation included:

- Precision
- Sensitivity (Recall)
- Specificity
- Confusion matrices
- ROC-AUC
- Average Precision
- Bootstrap confidence intervals
- Subgroup performance analysis

## Model Explainability

SHAP (SHapley Additive exPlanations) was used to investigate the contribution of individual features to the model's predictions.

Features such as haemoglobin, TSD, vitamin B12, ferritin, folate, and haematocrit were among the important contributors to the predictions.

An ablation experiment was also performed by removing selected laboratory markers to examine their influence on model performance.

## Repository Structure

```text
HemaSense-ML/
│
├── notebook/
│   └── HemaSense ML.ipynb
│
├── models/
│   ├── hemasense_multiclass.joblib
│   ├── hemasense_binary.joblib
│   └── hemasense_metadata.joblib
│
├── results/
│   └── final_model_results.csv
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone https://github.com/Obananob/Hemasense-ML.git
cd Hemasense-ML
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Loading the Trained Models

The trained models are saved using Joblib and include their preprocessing pipelines.

```python
import joblib

multiclass_model = joblib.load(
    "models/hemasense_multiclass.joblib"
)

binary_model = joblib.load(
    "models/hemasense_binary.joblib"
)
```

## Making Predictions

The multiclass model can predict the diagnostic category from new laboratory measurements.

```python
import pandas as pd

input_data = pd.DataFrame([{
    # Supply all 24 required features here
}])

prediction = multiclass_model.predict(input_data)[0]

probabilities = multiclass_model.predict_proba(input_data)[0]

print("Predicted category:", prediction)
print("Class probabilities:", probabilities)
```

The input must contain all 24 features with the same column names used during training.

## Limitations

Despite the strong test performance, several limitations should be considered.

- The models were developed and evaluated using a single dataset.
- Some input features may have contributed to the original diagnostic labelling, creating a potential target leakage concern.
- The dataset contains an imbalanced distribution across diagnostic categories.
- Independent external validation has not been performed.
- The dataset may not fully represent the populations and laboratory settings in which the models could eventually be used.

The unusually high predictive performance should therefore be interpreted with caution.

## Future Work

- External validation using independent clinical datasets.
- Further investigation of the original diagnostic labelling criteria.
- Development of a user-friendly web application.
- Evaluation using prospectively collected clinical data.
- Further assessment of model reliability across different populations and laboratory settings.

## Disclaimer

HemaSense ML is an educational and research project. It is not a clinically validated diagnostic system and should not be used independently to make medical diagnoses or treatment decisions.

## References

Kilicarslan, S., Celik, M., & Sahin, Ş. (2021). Hybrid models based on genetic algorithm and deep learning algorithms for nutritional Anemia disease classification. *Biomedical Signal Processing and Control, 63*, 102231.

https://doi.org/10.1016/j.bspc.2020.102231

**Dataset:** [Anemia Disease Dataset - Kaggle](https://www.kaggle.com/datasets/serhathoca/anemia-disease)

---

**Project:** HemaSense ML  
**Focus:** Machine Learning | Healthcare AI | Anaemia Classification
