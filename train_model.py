# train_model.py
# ---------------------------------
# Run this file LOCALLY only
# Do NOT run on Streamlit Cloud
# ---------------------------------

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score


def main():
    # Load dataset
    data = pd.read_csv("data.csv")

    # Encode target column (Pass = 1, Fail = 0)
    label_encoder = LabelEncoder()
    data["result"] = label_encoder.fit_transform(data["result"])

    # Features & target
    X = data[["study_hours", "attendance"]]
    y = data["result"]

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train model
    model = LogisticRegression()
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Model training completed")
    print(f"Accuracy: {accuracy * 100:.2f}%")

    # Save model
    joblib.dump(model, "model.pkl")
    print("Model saved as model.pkl")


if __name__ == "__main__":
    main()
