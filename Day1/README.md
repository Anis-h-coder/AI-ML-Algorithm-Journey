# Linear Regression — Student Exam Score Prediction

## 📌 Project Overview

This project implements **Linear Regression** to predict students' exam scores based on various academic, personal, and environmental factors.

The project focuses on understanding Linear Regression from the fundamentals by implementing the algorithm **from scratch using NumPy**, followed by an implementation using **Scikit-learn**.

Both approaches are evaluated and compared on the same test dataset.

---

## 🎯 Objectives

* Understand the intuition behind Linear Regression
* Understand the mathematical foundation of Linear Regression
* Implement Linear Regression from scratch
* Implement Gradient Descent using NumPy
* Handle missing values
* Encode categorical features
* Apply feature scaling
* Train and evaluate the model
* Compare a custom implementation with Scikit-learn
* Analyze model errors and predictions
* Create a reproducible machine learning workflow

---

## 📊 Dataset

**Dataset:** Student Performance Factors

The dataset contains information about students' academic performance and related factors.

### Dataset Information

* **Rows:** 6,607
* **Columns:** 20
* **Features:** 19
* **Target:** `Exam_Score`

### Example Features

* `Hours_Studied`
* `Attendance`
* `Parental_Involvement`
* `Access_to_Resources`
* `Sleep_Hours`
* `Previous_Scores`
* `Motivation_Level`
* `Tutoring_Sessions`
* `Family_Income`
* `Teacher_Quality`
* `School_Type`
* `Peer_Influence`
* `Physical_Activity`
* `Learning_Disabilities`
* `Parental_Education_Level`
* `Distance_from_Home`
* `Gender`

### Target

```text
Exam_Score
```

The objective is to predict a student's exam score.

---

## 🔍 Exploratory Data Analysis

The dataset was analyzed before model training.

### Data Quality

* Total rows: **6,607**
* Total columns: **20**
* Missing values: **235**
* Duplicate rows: **0**
* Missing target values: **0**

Missing values were found in:

| Feature                  | Missing Values |
| ------------------------ | -------------: |
| Teacher_Quality          |             78 |
| Parental_Education_Level |             90 |
| Distance_from_Home       |             67 |

EDA included:

* Target distribution
* Numerical feature analysis
* Scatter plots
* Correlation analysis
* Actual vs predicted visualization
* Training loss visualization

---

## 🛠️ Data Preprocessing

### 1. Train-Test Split

The dataset was divided into:

* **80% training data**
* **20% testing data**

```text
Training samples: 5,285
Testing samples: 1,322
```

### 2. Missing Value Handling

Numerical features:

```text
Median imputation
```

Categorical features:

```text
Most frequent value imputation
```

### 3. Categorical Encoding

Categorical features were converted using:

```text
OneHotEncoder
```

### 4. Feature Scaling

Numerical features were standardized using:

```text
StandardScaler
```

After preprocessing:

```text
Original features: 19
Processed features: 40
```

### ⚠️ Data Leakage Prevention

The preprocessing pipeline was fitted **only on the training data**.

```python
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)
```

This ensures that information from the test set does not influence the training process.

---

## 🧮 Linear Regression

Linear Regression models the relationship between input features and a continuous target.

The basic equation is:

```text
ŷ = XW + b
```

Where:

* `X` = input features
* `W` = model weights
* `b` = bias
* `ŷ` = predicted value

### Loss Function

Mean Squared Error (MSE) was used as the training loss.

```text
MSE = (1/n) Σ(y - ŷ)²
```

---

## 🔨 From-Scratch Implementation

Linear Regression was implemented using:

* NumPy
* Gradient Descent
* Mean Squared Error

The model starts with zero weights and iteratively updates the weights and bias to minimize the loss.

### Training Process

```text
Input Features
      ↓
Prediction
      ↓
Calculate Error
      ↓
Calculate MSE
      ↓
Calculate Gradients
      ↓
Update Weights
      ↓
Repeat
```

The training loss decreased significantly during the 1,000 training epochs, indicating successful convergence.

---

## 🤖 Scikit-learn Implementation

A second model was implemented using:

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train_processed, y_train)
```

The Scikit-learn implementation was then evaluated on the same test set.

---

## 📈 Model Evaluation

The following metrics were used:

* MAE
* MSE
* RMSE
* R² Score

### Results

| Metric | From Scratch | Scikit-learn |
| ------ | -----------: | -----------: |
| MAE    |       0.4789 |   **0.4524** |
| MSE    |       3.2855 |   **3.2560** |
| RMSE   |       1.8126 |   **1.8044** |
| R²     |       0.7676 |   **0.7696** |

### Interpretation

The Scikit-learn implementation achieved:

```text
MAE  = 0.4524
RMSE = 1.8044
R²   = 0.7696
```

The model explains approximately **77% of the variance** in exam scores.

The very small difference between the custom implementation and Scikit-learn confirms that the from-scratch Gradient Descent implementation is functioning correctly.

---

## 📊 Actual vs Predicted Analysis

The majority of predictions were close to the actual exam scores.

However, the model showed larger errors for some students with unusually high exam scores. This suggests that a simple linear model may not fully capture all the relationships between the available features and exam performance.

This provides an opportunity to explore more advanced algorithms in future experiments.

---

## 🧠 Key Learnings

Through this project, I learned:

* How Linear Regression works mathematically
* How Gradient Descent optimizes model parameters
* How to implement a machine learning algorithm from scratch
* How to preprocess mixed numerical and categorical data
* How to avoid data leakage
* How to evaluate regression models
* How to compare custom implementations with established ML libraries
* How to analyze prediction errors

---

## 🧰 Technologies Used

* Python
* NumPy
* Pandas
* Matplotlib
* Seaborn
* Scikit-learn
* Google Colab
* GitHub

---

## 📁 Project Structure

```text
Linear-Regression-Student-Performance/
│
├── Linear_Regression_Student_Performance.ipynb
├── StudentPerformanceFactors.csv
└── README.md
```

---

## 🚀 Future Improvements

Possible improvements include:

* Try Ridge Regression
* Try Lasso Regression
* Try Random Forest Regression
* Try Gradient Boosting
* Perform feature selection
* Perform hyperparameter tuning
* Investigate high-score prediction errors
* Compare multiple regression algorithms

---

## 👩‍💻 Author

**Ani**

Artificial Intelligence & Data Science

This project is part of my **AI/ML Algorithm Journey**, where I implement and study machine learning, deep learning, NLP, Generative AI, LLM, RAG, and AI Agent concepts through hands-on projects.
