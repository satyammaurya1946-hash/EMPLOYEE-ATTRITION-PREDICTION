# Employee Attrition Predictor (Neural Network)

A binary classification project that predicts whether an employee is likely to leave a company (**attrition**), built using a feedforward neural network in TensorFlow/Keras.

## Overview

Employee attrition is framed as a binary classification problem — an employee either **stays (0)** or **leaves (1)**. The project builds, trains, and evaluates two neural network variants (with and without Dropout regularization) to predict this outcome from employee attributes, and compares their performance.

## Dataset

The dataset (`employee_attrition.csv`) contains employee records with the following features:

| Feature | Description |
|---|---|
| `Age` | Employee age |
| `MonthlyIncome` | Monthly salary |
| `YearsAtCompany` | Tenure at the company |
| `WorkingHours` | Average working hours |
| `JobSatisfaction` | Job satisfaction rating |
| `WorkLifeBalance` | Work-life balance rating |
| `DistanceFromHome` | Commute distance |
| `OverTimeHours` | Overtime hours worked |
| `PerformanceRating` | Performance rating |
| `Attrition` | Target variable (0 = Stay, 1 = Leave) |

## Approach

1. **Data exploration** — inspected shape, data types, missing values, and class distribution using `pandas`.
2. **Preprocessing** — split data into 80% training / 20% testing, and applied `StandardScaler` (fit on training data only, then applied to both sets) to normalize the input features.
3. **Model architecture** — built a `Sequential` neural network:
   - Input layer: 9 features
   - Hidden layer 1: 16 neurons, ReLU activation
   - Hidden layer 2: 8 neurons, ReLU activation
   - Output layer: 1 neuron, Sigmoid activation (for binary classification)
4. **Training** — compiled with the Adam optimizer and binary cross-entropy loss, trained for 22 epochs with a validation split.
5. **Regularization comparison** — built a second version of the same architecture with `Dropout(0.2)` after each hidden layer to reduce overfitting, and trained it under identical conditions.
6. **Evaluation** — compared training/validation accuracy and loss curves for both models, and evaluated both on the held-out test set.
7. **Inference** — used the trained model to predict the outcome for a new, unseen employee record.

## Results

| Model | Test Accuracy | Test Loss |
|---|---|---|
| Baseline (no Dropout) | 79.17% | 8.58 |
| With Dropout (0.2) | 80.00% | 0.66 |

The Dropout model achieved slightly higher test accuracy and a substantially lower test loss, indicating better generalization and reduced overfitting compared to the baseline model.

## Tech Stack

- Python
- Pandas, NumPy
- TensorFlow / Keras
- Scikit-learn (`train_test_split`, `StandardScaler`)
- Matplotlib (accuracy/loss visualization)

## Files

- `infoseek_project.ipynb` — Jupyter notebook with the full workflow (EDA, preprocessing, model building, training, evaluation, inference)
- `employee_attrition.csv` — dataset used for training and evaluation

## How to Run

1. Install dependencies:
   ```bash
   pip install pandas numpy tensorflow scikit-learn matplotlib
   ```
2. Open and run `infoseek_project.ipynb` in Jupyter Notebook or JupyterLab.
3. The notebook will train both models, plot accuracy/loss curves, and print test evaluation results.

## Key Learnings

- How to preprocess tabular data for a neural network (scaling, train/test split).
- How to design a simple feedforward network for binary classification (ReLU + Sigmoid).
- The effect of Dropout regularization on reducing overfitting and improving generalization.
