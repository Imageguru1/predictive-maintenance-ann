# Predictive Maintenance Using Artificial Neural Networks

## Project Overview

This project explores the application of Artificial Neural Networks (ANNs) for predictive maintenance in industrial environments.

The objective is to predict machine failure using operational measurements such as air temperature, process temperature, rotational speed, torque, and tool wear.

The project uses the AI4I 2020 Predictive Maintenance Dataset from the UCI Machine Learning Repository.

## Objectives

- Understand and analyze industrial sensor data.
- Perform exploratory data analysis (EDA).
- Identify relationships between machine operating conditions and failures.
- Prepare data for binary classification.
- Develop an ANN using PyTorch.
- Evaluate the model using appropriate classification metrics.

## Dataset

**Dataset:** AI4I 2020 Predictive Maintenance Dataset

**Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)

- Number of observations: 10,000
- Number of original columns: 14
- Problem type: Binary classification
- Target variable: `Machine failure`

### Selected Features

- Type
- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear

### Target

`Machine failure`

- 0: No machine failure
- 1: Machine failure

Individual failure-mode columns are excluded from the input features to avoid target leakage.

## Project Structure

01-predictive-maintenance-ann/
├── data/
├── notebooks/
│   ├── 01_predictive_maintenance_eda.ipynb
│   ├── 02_predictive_maintenance_baselines.ipynb
│   ├── 03_model_improvement_and_tuning.ipynb
│   └── 04_final_model_and_evaluation.ipynb
├── models/
│   ├── predictive_maintenance_model.joblib
│   └── decision_threshold.json
├── results/
│   └── confusion_matrix.png
├── src/
├── README.md
├── requirements.txt
└── .gitignore

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- PyTorch
- Google Colab
- Git and GitHub


## Evaluation Metrics

The models will be evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC-AUC
- PR-AUC

## Important Notes

This project is intended as a learning and experimentation project. The AI4I dataset is synthetic and does not establish real-world industrial deployment performance.

The train-test split and preprocessing strategy will be documented alongside subsequent experiments.

### Day 2 — Preprocessing and Classical ML Baselines

**Highlights:**

- Implemented a reusable preprocessing pipeline using Scikit-learn.
- Applied median imputation and StandardScaler to numerical features.
- Applied one-hot encoding to categorical features.
- Implemented Logistic Regression as a baseline classifier.
- Implemented Random Forest for nonlinear classification.
- Evaluated models using Accuracy, Precision, Recall, F1-score, ROC-AUC and PR-AUC.
- Generated confusion matrices and ROC/Precision-Recall curves.
- Performed five-fold stratified cross-validation.
- Analyzed Random Forest feature importance.

**Key Learnings:**

- Scikit-learn Pipeline and ColumnTransformer.
- Logistic Regression and sigmoid probability estimation.
- Random Forest and ensemble learning.
- Class imbalance and class-weight handling.
- Confusion matrix interpretation.
- ROC-AUC versus PR-AUC.
- Cross-validation and model generalization.
- Feature importance and model comparison.

**Next:** Day 3 — Artificial Neural Network implementation using PyTorch.
### Day 3 – Model Improvement and Hyperparameter Tuning

**Completed work:**
- Implemented Random Forest hyperparameter tuning using RandomizedSearchCV.
- Used StratifiedKFold cross-validation.
- Optimized the model using Average Precision.
- Evaluated the tuned model on the held-out test set.
- Analyzed the confusion matrix, classification report and ROC-AUC.
- Investigated feature importance.

**Key learnings:**
- Understanding the impact of Random Forest hyperparameters.
- Hyperparameter optimization and cross-validation.
- Precision-recall trade-offs in imbalanced classification.
- Feature importance and model interpretability.

**Next:** Final model selection, threshold analysis and project documentation.
## Day 4 – Final Model Evaluation and Project Completion

### Work completed
- Created a separate fitting and validation split.
- Performed Random Forest hyperparameter tuning using RandomizedSearchCV.
- Used validation data for classification threshold analysis.
- Retrained the selected model using the complete training dataset.
- Evaluated the final model on the held-out test set.
- Saved the complete preprocessing and prediction pipeline using Joblib.
- Saved the classification threshold separately.
- Tested inference on a new machine observation.

### Evaluation
The final model was evaluated using:
- Precision
- Recall
- F1-score
- Average Precision (PR-AUC)
- ROC-AUC
- Confusion Matrix

### Key learnings
- Model selection and hyperparameter optimization.
- Validation-based threshold selection.
- Precision-recall trade-offs in predictive maintenance.
- Model persistence and reproducible inference pipelines.

### Dataset limitation
The AI4I 2020 dataset is synthetic. Its evaluation results should not be interpreted as evidence of performance in a real industrial environment.

### Project status
Project 1 completed: Predictive Maintenance using Machine Learning.


## Author

Gurava Reddy

**Focus Areas:** Deep Learning, Machine Learning, Computer Vision, Robotics and Industrial AI.