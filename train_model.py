
import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Load dataset
DATASET_PATH = "dataset/asl_dataset.csv"

data = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully!")
print("\nNumber of samples:", len(data))

# 2. Check collected letters
print("\nSamples per letter:")
print(data["label"].value_counts().sort_index())

# 3. Separate features and labels
X = data.drop("label", axis=1)
y = data["label"]

# Check dataset
if X.shape[1] != 63:
    raise ValueError("Expected 63 hand coordinates!")

if y.nunique() < 2:
    raise ValueError("Collect at least two different letters!")

if y.value_counts().min() < 2:
    raise ValueError("Not enough samples for each letter!")

# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# 5. Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42
)

# 6. Train model
print("\nTraining model...")

model.fit(X_train, y_train)

print("Training completed!")

# 7. Evaluate model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# 8. Save model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/signspeak_model.pkl")

print("\nModel saved successfully!")
print("Location: models/signspeak_model.pkl")
