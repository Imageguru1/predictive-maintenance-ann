# Predictive Maintenance Using Classical Machine Learning and Deep Learning

A machine learning project for predicting machine failures using the **AI4I 2020 Predictive Maintenance Dataset**. This project explores exploratory data analysis, classical machine learning, Artificial Neural Networks (ANNs) implemented using PyTorch, and comparative model evaluation.

## Project Overview

Predictive maintenance uses machine learning to identify potential equipment failures before they occur. The objective of this project is to develop and evaluate classification models that predict whether a machine will experience a failure based on its operating conditions and sensor measurements.

The project covers:

- Exploratory Data Analysis (EDA)
- Classical Machine Learning model development
- Hyperparameter tuning
- Artificial Neural Network implementation using PyTorch
- Evaluation using classification and ranking metrics
- Comparative evaluation of classical ML and deep learning models

## Dataset

**AI4I 2020 Predictive Maintenance Dataset**

- Source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
- Number of observations: 10,000
- Prediction target: `Machine failure`
- Problem type: Binary classification

### Selected Features

- Type
- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear

UID, Product ID, and individual failure-mode indicators were excluded from the predictive feature set to avoid identifier contamination and target leakage.

## Repository Structure

```text
predictive-maintenance-ann/
│
├── data/
│   └── .gitkeep
│
├── models/
│   ├── classical_ml/
│   └── ann/
│
├── notebooks/
│   ├── 01_predictive_maintenance_eda.ipynb
│   │
│   ├── classical_ml/
│   │   ├── 02_predictive_maintenance_baselines.ipynb
│   │   ├── 03_classical_ml_tuning.ipynb
│   │   └── 04_classical_ml_evaluation.ipynb
│   │
│   └── ann/
│       ├── 05_ann_data_preparation.ipynb
│       ├── 06_ann_implementation_pytorch.ipynb
│       ├── 07_ann_training_pytorch.ipynb
│       ├── 08_ann_evaluation.ipynb
│       └── 09_model_comparison.ipynb
│
├── results/
│   ├── classical_ml/
│   ├── ann/
│   └── comparison/
│
├── src/
│   ├── evaluation.py
│   └── preprocessing.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Methodology

### 1. Exploratory Data Analysis

- Dataset inspection and statistical summaries
- Target class distribution analysis
- Feature distributions and relationships
- Correlation analysis
- Identification of class imbalance

### 2. Classical Machine Learning

Implemented and evaluated:

- Logistic Regression
- Random Forest

Hyperparameter tuning was performed for Random Forest using cross-validation and average precision as the optimization metric.

### 3. Artificial Neural Network

Implemented a feedforward neural network using PyTorch.

Architecture:

- Input layer: 8 features
- Hidden layer 1: 64 neurons, ReLU
- Hidden layer 2: 32 neurons, ReLU
- Output layer: 1 neuron, logits

Training configuration:

- Loss function: BCEWithLogitsLoss
- Optimizer: Adam
- Learning rate: 0.001
- Batch size: 64
- Positive-class weighting to address class imbalance

### 4. Model Evaluation and Comparison

All three models were evaluated using the same stratified train-validation-test split:

- Training: 70%
- Validation: 15%
- Testing: 15%
- Random state: 42

Decision thresholds were selected using validation data by maximizing the F1-score. Final performance was measured on the held-out test set.

Evaluation metrics:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC (Average Precision)

## Experimental Results

### Model Comparison

| Metric | Logistic Regression | Random Forest | ANN |
|---|---:|---:|---:|
| Accuracy | 0.9620 | **0.9807** | 0.9647 |
| Precision | 0.4250 | **0.7292** | 0.4783 |
| Recall | 0.3333 | **0.6863** | 0.4314 |
| F1-score | 0.3736 | **0.7071** | 0.4536 |
| ROC-AUC | 0.9034 | **0.9657** | 0.9200 |
| PR-AUC | 0.3856 | **0.7819** | 0.4629 |

### Best Performing Model

Random Forest achieved the strongest overall performance among the three evaluated models.

On the test set, it achieved:

- Accuracy: 98.07%
- Precision: 72.92%
- Recall: 68.63%
- F1-score: 70.71%
- ROC-AUC: 96.57%
- PR-AUC: 78.19%

It detected 35 out of 51 machine failures, with 13 false positives.

### Visual Results

**Model comparison**

![Model Comparison](results/comparison/model_comparison_bar_chart.png)

**ROC and Precision-Recall curves**

![ROC and PR Comparison](results/comparison/roc_pr_comparison.png)

**ANN evaluation**

![ANN Confusion Matrix](results/ann/ann_confusion_matrix.png)

![ANN ROC and PR Curves](results/ann/ann_roc_pr_curves.png)

## Installation

Clone the repository:

```bash
git clone https://github.com/Imageguru1/predictive-maintenance-ann.git
cd predictive-maintenance-ann
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch Jupyter:

```bash
jupyter notebook
```

Run the notebooks in numerical order, beginning with EDA.

Download the AI4I 2020 dataset from the UCI repository and place it in the `data/` directory when running the local workflow. The raw dataset is excluded from Git.

## Project Status

- [x] Exploratory Data Analysis
- [x] Classical ML baseline implementation
- [x] Classical ML hyperparameter tuning
- [x] Classical ML evaluation
- [x] ANN data preparation
- [x] ANN implementation using PyTorch
- [x] ANN training and evaluation
- [x] Common-split model comparison
- [x] Comparative result visualizations

## Limitations

- The AI4I 2020 dataset is synthetic and does not establish real-world industrial performance.
- The dataset is imbalanced, making precision, recall, F1-score and PR-AUC particularly important.
- Results are based on one stratified train-validation-test split.
- Threshold selection and model evaluation do not establish generalization to unseen industrial environments.
- Further validation on real industrial sensor data is necessary.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- PyTorch
- Joblib
- Jupyter Notebook

## Author

**Gurava Reddy**

GitHub: [Imageguru1](https://github.com/Imageguru1)

---

*This project was developed for learning and experimentation in predictive maintenance, classical machine learning, and deep learning.*