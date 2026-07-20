# 🏠 Housing Price Prediction System From Scratch

A complete **Machine Learning Housing Price Prediction System** built entirely from scratch using **Python, NumPy, Pandas, and Matplotlib** without using Scikit-learn for the core algorithms.

This project predicts housing prices by implementing and comparing multiple regression techniques while addressing real-world data challenges such as missing values, outliers, multicollinearity, and non-linear relationships.

---

## 📌 Project Objective

The objective of this project is to build a complete regression pipeline capable of accurately predicting housing prices while understanding the mathematical and statistical foundations behind Machine Learning algorithms.

Unlike traditional projects that rely on Scikit-learn, every core regression algorithm was implemented manually to gain a deeper understanding of optimization, model evaluation, and statistical validation.

---

## 🚀 Features

- Simple Linear Regression (Gradient Descent)
- Multiple Linear Regression
- Ridge (L2) Regularization
- Lasso (L1) Regularization
- Polynomial Regression (Degree 1–5)
- Ensemble Learning
- Feature Engineering
- Missing Value Imputation
- IQR Outlier Detection & Removal
- Multicollinearity Analysis (VIF)
- Forward Feature Selection
- Backward Elimination
- K-Fold Cross Validation
- Learning Curves
- Validation Curves
- Bootstrap Confidence Intervals
- AIC & BIC Model Selection
- Unit Testing
- Reproducible Experiments

---

# 📂 Project Structure

```
Housing_Regression/
│
├── config.py                 # Random seed configuration
├── data.py                   # Dataset generation
├── simple_lr.py              # Simple Linear Regression
├── multiple_lr.py            # Multiple Regression + Ridge + Lasso
├── polynomial_lr.py          # Polynomial Regression
├── ensemble.py               # Ensemble Learning
├── utils.py                  # Utility functions
├── plots.py                  # Visualization utilities
├── tests.py                  # Unit tests
├── main.py                   # Main execution file
│
├── Part1_Analysis.txt
├── Part2_Analysis.txt
├── Part3_Analysis.txt
├── Part4_Analysis.txt
│
├── requirements.txt
└── README.md
```

---

# 📊 Dataset

The synthetic dataset contains **10,000 housing records** with the following features:

- Area (sq ft)
- Bedrooms
- Bathrooms
- Age
- Distance from City
- Crime Rate
- School Rating
- Garage Spaces
- Basement Area
- House Price (Target)

The dataset intentionally includes:

- 5% Missing Values
- 2% Outliers
- Feature Correlation
- Non-linear Relationships
- Random Noise

to simulate real-world housing data.

---

# 🔥 Machine Learning Pipeline

## Part 1 — Simple Linear Regression

- Gradient Descent from Scratch
- Learning Rate Scheduling
- Convergence Detection
- Missing Value Imputation
- IQR Outlier Removal
- Confidence Intervals
- Residual Analysis

---

## Part 2 — Multiple Linear Regression

- Multiple Regression
- Ridge Regression
- Lasso Regression
- Feature Engineering
- Variance Inflation Factor (VIF)
- Forward Selection
- Backward Elimination
- K-Fold Cross Validation

---

## Part 3 — Polynomial Regression

- Polynomial Features (Degree 1–5)
- Validation Curves
- Learning Curves
- Bias–Variance Analysis
- AIC & BIC Model Selection

---

## Part 4 — Model Comparison

Compared:

- Simple Linear Regression
- Multiple Linear Regression
- Polynomial Regression
- Ensemble Model

Evaluation Metrics:

- RMSE
- MAE
- MAPE
- R² Score
- Bootstrap Confidence Intervals

---

# 📈 Final Results

| Model | RMSE |
|-------|------:|
| Simple Linear Regression | **0.3929** |
| Polynomial Regression | **0.3916** |
| Multiple Linear Regression | **0.9237** |
| Ensemble Model | **0.4019** |

### 🏆 Best Model

**Polynomial Regression**

It achieved the lowest prediction error by effectively capturing the non-linear relationship between house area and price.

---

# 🛠 Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib

> **No Scikit-learn was used for implementing the core machine learning algorithms.**

---

# ▶️ How to Run

Clone the repository:

```bash
git clone https://github.com/atharvabht/housing-price-prediction-from-scratch.git
```

Navigate to the project:

```bash
cd housing-price-prediction-from-scratch
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python main.py
```

Run unit tests:

```bash
python tests.py
```

---

# 📚 Key Learning Outcomes

Through this project, I gained practical experience in:

- Machine Learning algorithms from scratch
- Optimization using Gradient Descent
- Data preprocessing
- Feature Engineering
- Statistical model evaluation
- Regularization Techniques
- Bias–Variance Tradeoff
- Model Comparison
- Software Testing
- Reproducible Machine Learning

---

# 📌 Future Improvements

- Train on real-world housing datasets
- Hyperparameter optimization
- Interactive Streamlit dashboard
- REST API deployment
- Docker containerization
- Cloud deployment

---

# 👨‍💻 Author

**Atharva Bhatt**

Applied Machine Learning Intern | Python Developer | Machine Learning Enthusiast

GitHub: https://github.com/atharvabht

LinkedIn: https://www.linkedin.com/in/atharvabhat/

---

⭐ If you found this project useful, consider giving it a star!
