import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

df = pd.read_csv("Dataset/balanced_urls.csv")

df["label"] = df["result"].map({0: "good", 1: "bad"})

X = df["url"]
y = df["label"]

pipeline = Pipeline([
    ("vectorizer", TfidfVectorizer(
        token_pattern=r"[A-Za-z0-9.]+",
        lowercase=True,
        ngram_range=(1, 2),
        max_features=70000
    )),
    ("model", LogisticRegression(max_iter=1200))
])

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.20)

pipeline.fit(x_train, y_train)

print("Training accuracy:", pipeline.score(x_train, y_train))
print("Testing accuracy:", pipeline.score(x_test, y_test))

joblib.dump(pipeline, "model/model.joblib")

print("Model saved to model folder")
