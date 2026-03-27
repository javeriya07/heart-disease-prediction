import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pickle

# Load dataset
data = pd.read_csv('dataset.csv')

# 🔥 Convert categorical columns to numeric
data = data.replace({
    'sex': {'Male': 1, 'Female': 0}
})

# If more text columns exist, convert automatically
data = pd.get_dummies(data, drop_first=True)

# Features & target
X = data.drop('target', axis=1)
y = data['target']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)

# Save model
with open('model.pkl', 'wb') as file:
    pickle.dump(model, file)
    # Save column names
with open('columns.pkl', 'wb') as f:
    pickle.dump(X.columns, f)