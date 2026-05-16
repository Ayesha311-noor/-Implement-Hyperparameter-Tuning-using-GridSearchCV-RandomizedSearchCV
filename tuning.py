# ================= IMPORTS =================
import pandas as pd
import re
import string
import time
import joblib
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

import matplotlib.pyplot as plt

# ================= NLTK SETUP =================
nltk.download('stopwords')
nltk.download('wordnet')

# ================= LOAD DATA =================
df = pd.read_csv("dataset.csv")

print("\nDataset Loaded:")
print(df.head())

# ================= PREPROCESSING =================
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    words = text.split()

    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

df["clean_text"] = df["text"].apply(clean_text)

# ================= FEATURES =================
X = df["clean_text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =====================================================
# 🔹 BASELINE MODEL
# =====================================================
print("\n===== BASELINE MODEL =====")

baseline = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("model", LogisticRegression())
])

baseline.fit(X_train, y_train)
pred = baseline.predict(X_test)

baseline_acc = accuracy_score(y_test, pred)

print("Baseline Accuracy:", baseline_acc * 100)

# =====================================================
# 🔹 GRID SEARCH
# =====================================================
print("\n===== GRID SEARCH =====")

grid_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("model", LogisticRegression())
])

param_grid = {
    "tfidf__ngram_range": [(1,1), (1,2)],
    "model__C": [0.1, 1, 10],
    "model__solver": ["liblinear", "lbfgs"]
}

grid = GridSearchCV(grid_pipeline, param_grid, cv=3, n_jobs=-1)

grid.fit(X_train, y_train)

grid_pred = grid.predict(X_test)
grid_acc = accuracy_score(y_test, grid_pred)

print("Best Params:", grid.best_params_)
print("Grid Accuracy:", grid_acc * 100)

# =====================================================
# 🔹 RANDOM SEARCH
# =====================================================
print("\n===== RANDOM SEARCH =====")

random_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("model", LogisticRegression())
])

param_dist = {
    "tfidf__ngram_range": [(1,1), (1,2)],
    "model__C": [0.01, 0.1, 1, 10, 100],
    "model__solver": ["liblinear", "lbfgs"]
}

random = RandomizedSearchCV(
    random_pipeline,
    param_distributions=param_dist,
    n_iter=5,
    cv=3,
    random_state=42,
    n_jobs=-1
)

random.fit(X_train, y_train)

random_pred = random.predict(X_test)
random_acc = accuracy_score(y_test, random_pred)

print("Best Params:", random.best_params_)
print("Random Accuracy:", random_acc * 100)

# =====================================================
# 🔹 COMPARISON
# =====================================================
print("\n===== FINAL COMPARISON =====")

print("Baseline Accuracy:", baseline_acc * 100)
print("GridSearch Accuracy:", grid_acc * 100)
print("RandomSearch Accuracy:", random_acc * 100)

# =====================================================
# 🔹 SAVE BEST MODEL
# =====================================================
best_model = grid.best_estimator_
joblib.dump(best_model, "best_model.pkl")

print("\nModel Saved as best_model.pkl")

# =====================================================
# 🔹 PREDICTION SYSTEM
# =====================================================
while True:
    text = input("\nEnter text (or type 'exit'): ")

    if text == "exit":
        break

    clean = clean_text(text)
    result = best_model.predict([clean])

    print("Prediction:", result[0])