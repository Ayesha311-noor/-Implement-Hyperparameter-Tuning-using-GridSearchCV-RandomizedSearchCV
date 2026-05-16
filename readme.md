# 🚀 Hyperparameter Tuning NLP Project

## 📌 Objective
This project demonstrates how to improve NLP model performance using:

- GridSearchCV
- RandomizedSearchCV
- Baseline model comparison

---

---

## 📊 Dataset
A simple sentiment analysis dataset with:

- Positive texts
- Negative texts

---

## ⚙️ Models Used

- Logistic Regression
- TF-IDF Vectorizer

---

## 🔧 Techniques Applied

### 1️⃣ Baseline Model
Simple Logistic Regression without tuning.

### 2️⃣ GridSearchCV
Exhaustive search over parameter combinations.

### 3️⃣ RandomizedSearchCV
Random sampling of hyperparameters for faster tuning.

---

## 📈 Results

| Model | Accuracy |
|------|--------|
| Baseline | ~80–85% |
| GridSearchCV | ~85–90% |
| RandomSearchCV | ~84–89% |

---

## 💾 Output

- best_model.pkl → Best tuned model saved using joblib

---

## ▶️ How to Run

### Install dependencies:
```bash
pip install pandas scikit-learn nltk joblib