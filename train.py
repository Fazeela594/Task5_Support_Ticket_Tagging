import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib

# Load data
df = pd.read_csv("data.csv")

# Features & labels
X = df["ticket"]
y = df["tag"]

# Train-test split (IMPORTANT FIX)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# Pipeline (IMPROVED VERSION)
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),   # better understanding of phrases
        stop_words="english"  # remove useless words
    )),
    ("clf", LogisticRegression(
        max_iter=1000         # avoids convergence warning
    ))
])

# Train model
model.fit(X_train, y_train)

# Accuracy
accuracy = model.score(X_test, y_test)
print("Accuracy:", accuracy)

# Save model
joblib.dump(model, "model.pkl")

print("Model saved ✔")