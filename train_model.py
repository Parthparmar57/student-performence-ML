import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
import joblib

# Load data
data = pd.read_csv("data.csv")

# Encode PASS/FAIL
le = LabelEncoder()
data['result'] = le.fit_transform(data['result'])  # Pass=1, Fail=0

# Features and target
X = data[['study_hours', 'attendance']]
y = data['result']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Save model
joblib.dump(model, "model.pkl")

print("Model trained and saved as model.pkl")
