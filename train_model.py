"""Train the spam classifier and save it to model/spam_model.joblib."""
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

DATA_PATH = "data/spam.csv"
MODEL_PATH = "model/spam_model.joblib"


def load_data(path=DATA_PATH):
    # latin-1 handles the popular Kaggle "SMS Spam Collection" file too
    df = pd.read_csv(path, encoding="latin-1")
    # Support Kaggle format (v1 = label, v2 = text)
    if {"v1", "v2"}.issubset(df.columns):
        df = df.rename(columns={"v1": "label", "v2": "text"})
    df = df[["label", "text"]].dropna()
    df["target"] = (df["label"].str.lower() == "spam").astype(int)
    return df


def build_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english",
                                  ngram_range=(1, 2), sublinear_tf=True)),
        ("clf", MultinomialNB(alpha=0.3)),
    ])


def train(save=True):
    df = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["target"], test_size=0.25, random_state=42,
        stratify=df["target"])
    model = build_pipeline().fit(X_train, y_train)
    pred = model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, pred):.3f}")
    print(classification_report(y_test, pred, target_names=["ham", "spam"], zero_division=0))
    # Refit on all data for the final model
    model = build_pipeline().fit(df["text"], df["target"])
    if save:
        joblib.dump(model, MODEL_PATH)
        print(f"Saved model to {MODEL_PATH}")
    return model


if __name__ == "__main__":
    train()
