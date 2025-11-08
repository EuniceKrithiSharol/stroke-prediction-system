import pandas as pd
import joblib

# 1. Load saved model
model = joblib.load("models/stroke_model.pkl")

# 2. Example patient data
new_patient = {
    "gender": "Male",
    "age": 65,
    "hypertension": 1,
    "heart_disease": 0,
    "ever_married": "Yes",
    "work_type": "Private",
    "Residence_type": "Urban",
    "avg_glucose_level": 105.5,
    "bmi": 28.4,
    "smoking_status": "formerly smoked"
}

# 3. Convert to DataFrame
new_data = pd.DataFrame([new_patient])

# 4. Predict
proba = model.predict_proba(new_data)[:,1][0]
prediction = model.predict(new_data)[0]

print("Stroke Risk Probability:", round(proba*100, 2), "%")
print("Prediction (0=No Stroke, 1=Stroke):", prediction)
