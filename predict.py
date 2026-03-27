import pickle
import pandas as pd

# Load model
with open('model.pkl', 'rb') as file:
    model = pickle.load(file)

# Load columns
with open('columns.pkl', 'rb') as f:
    columns = pickle.load(f)

# Create input (example)
input_dict = {
    'age': 52,
    'sex': 'Male',
    'cp': 0,
    'trestbps': 125,
    'chol': 212,
    'fbs': 0,
    'restecg': 1,
    'thalach': 168,
    'exang': 0,
    'oldpeak': 1.0,
    'slope': 2,
    'ca': 2,
    'thal': 3
}

# Convert to DataFrame
input_df = pd.DataFrame([input_dict])

# 🔥 Apply same preprocessing
input_df = input_df.replace({'sex': {'Male': 1, 'Female': 0}})
input_df = pd.get_dummies(input_df)

# Align columns with training data
input_df = input_df.reindex(columns=columns, fill_value=0)

# Predict
prediction = model.predict(input_df)

if prediction[0] == 1:
    print("⚠️ High risk of Heart Disease")
else:
    print("✅ Low risk of Heart Disease")