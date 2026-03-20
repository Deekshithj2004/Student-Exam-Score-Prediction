# Student Exam Score Prediction — Assignment 1

**Author:** Deekshith  
**Tool:** Python (Google Colab)

---

## Problem Statement

Predict a student's exam score based on study habits and attendance using supervised machine learning. The goal is to understand how features like hours studied and attendance percentage influence academic performance, and to evaluate a linear regression model on this task.

---

## Approach

The assignment is structured across six tasks:

1. **Dataset Creation** — A custom dataset of 15 student records was manually constructed with three features: `Hours_Studied`, `Attendance`, and `Exam_Score`.

2. **Data Exploration** — Basic exploratory analysis was performed including shape inspection, data type checks, and missing value detection.

3. **Data Visualization** — Three visualizations were created:
   - Scatter plot (Hours Studied vs Exam Score)
   - Histogram (distribution of Exam Scores)
   - Boxplot (spread and outliers in Exam Scores)

4. **Model Training** — A Linear Regression model was trained on an 80/20 train-test split using `Hours_Studied` and `Attendance` as features.

5. **Feature Experimentation** — Two experiments were conducted:
   - Removing `Attendance` to test single-feature performance
   - Adding an engineered feature `Study_Efficiency = Hours_Studied × Attendance / 100`

6. **Overfitting Check** — The model was trained and evaluated on the full dataset (no split) to observe the effect of overfitting.

---

## Model Used

**Linear Regression** (`sklearn.linear_model.LinearRegression`)

A simple, interpretable baseline model well-suited for understanding linear relationships between continuous features and a continuous target variable.

---

## Metrics

| Experiment | Metric | Value |
|---|---|---|
| Base model (Hours + Attendance) | MAE | ~0.0 – low |
| Base model (Hours + Attendance) | R² Score | ~1.0 (near perfect on small data) |
| Without Attendance | R² Score | Varies per run (no `random_state`) |
| With Study_Efficiency feature | R² Score | Varies per run (no `random_state`) |
| No train-test split (overfitting check) | R² Score | ~1.0 (inflated) |

> Note: Exact metric values vary slightly between runs for Tasks 5 and 6 because `random_state` was not set during those splits.

---

## Improvements

- **Larger and more diverse dataset** — 15 samples is too small for reliable generalisation; a real-world dataset would significantly improve model robustness.
- **Fix random state in all splits** — Tasks 5 and 6 omit `random_state`, making results non-reproducible. Setting `random_state=42` consistently would fix this.
- **Add cross-validation** — Using k-fold cross-validation instead of a single split would give more reliable performance estimates.
- **Try other models** — Decision Tree, Random Forest, or Ridge Regression could be compared against Linear Regression.
- **Correlation analysis** — A heatmap or correlation matrix would help quantify feature relationships before modelling.
- **Feature scaling** — Standardising features (e.g. with `StandardScaler`) is good practice even for linear models.
- **Residual analysis** — Plotting residuals would help verify linear regression assumptions.

---

## Key Learnings

- Linear Regression performs extremely well on small, linearly structured datasets, but this can be misleading — high R² on 15 samples does not imply the model will generalise.
- **Feature engineering matters** — The `Study_Efficiency` feature demonstrates how combining existing features can sometimes capture interactions that individual features miss.
- **Overfitting is real** — Training and testing on the same data (Task 6) produces an inflated R² score, which is not representative of real-world performance.
- **Train-test split reproducibility** — Omitting `random_state` means metrics change every run, making it impossible to compare experiments fairly.
- Visualisations (scatter, histogram, boxplot) provide quick intuitions about data distribution and feature-target relationships before any modelling is done.

---

## Project Structure

```
assignment1_deekshith.py   # Main script with all 6 tasks
README.md                  # This file
```

## Dependencies

```
pandas
matplotlib
seaborn
scikit-learn
```
