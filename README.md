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

```text
predictive-maintenance-ann/
│
├── data/
├── notebooks/
│   └── 01_predictive_maintenance_eda.ipynb
├── results/
├── models/
├── src/
├── README.md
├── requirements.txt
└── .gitignore
```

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

## Author

Gurava Reddy

**Focus Areas:** Deep Learning, Machine Learning, Computer Vision, Robotics and Industrial AI.