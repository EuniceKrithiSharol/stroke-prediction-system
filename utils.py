import pandas as pd

def format_patient_input(
    gender, age, hypertension, heart_disease, ever_married,
    work_type, residence_type, glucose, bmi, smoking_status
):
    return pd.DataFrame([{
        "gender": gender,
        "age": age,
        "hypertension": hypertension,
        "heart_disease": heart_disease,
        "ever_married": ever_married,
        "work_type": work_type,
        "Residence_type": residence_type,
        "avg_glucose_level": glucose,
        "bmi": bmi,
        "smoking_status": smoking_status
    }])
