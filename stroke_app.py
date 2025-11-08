import pandas as pd
import joblib
import tkinter as tk
from tkinter import messagebox
import ttkbootstrap as ttk
from ttkbootstrap.constants import *

# ---------------- Load Model ----------------
try:
    model = joblib.load("stroke_model.sav")
    model_columns = joblib.load("model_columns.sav")
except:
    messagebox.showerror("Model Missing", 
                         "Model files not found (stroke_model.sav, model_columns.sav).\nTrain model first.")
    exit()


# ---------------- Prediction Function ----------------
def predict_stroke():
    try:
        data = {
            'gender': gender_var.get(),
            'age': float(age_var.get()),
            'hypertension': 1 if hypertension_var.get() == "Yes" else 0,
            'heart_disease': 1 if heart_var.get() == "Yes" else 0,
            'ever_married': married_var.get(),
            'work_type': work_var.get(),
            'Residence_type': residence_var.get(),
            'avg_glucose_level': float(glucose_var.get()),
            'bmi': float(bmi_var.get()),
            'smoking_status': smoke_var.get()
        }

        df = pd.DataFrame([data])
        df = pd.get_dummies(df)
        df = df.reindex(columns=model_columns, fill_value=0)

        result = model.predict(df)[0]

        if result == 1:
            result_label.config(text="⚠ HIGH STROKE RISK ⚠\nConsult a doctor immediately.", bootstyle="danger")
        else:
            result_label.config(text="✅ LOW STROKE RISK ✅\nNo immediate concern.", bootstyle="success")

    except Exception as e:
        messagebox.showerror("Input Error", f"Please check values.\n\n{e}")


# ---------------- UI Window ----------------
app = ttk.Window(title="Stroke Prediction System", themename="flatly", size=(600, 520))
font_large = ("Segoe UI", 12)

ttk.Label(app, text="🧠 Stroke Risk Prediction System", font=("Segoe UI", 18, "bold")).pack(pady=15)

frame = ttk.Frame(app)
frame.pack(pady=10)

# Variables
gender_var = ttk.StringVar(value="Female")
age_var = ttk.StringVar(value="45")
hypertension_var = ttk.StringVar(value="No")
heart_var = ttk.StringVar(value="No")
married_var = ttk.StringVar(value="Yes")
work_var = ttk.StringVar(value="Private")
residence_var = ttk.StringVar(value="Urban")
glucose_var = ttk.StringVar(value="100")
bmi_var = ttk.StringVar(value="23")
smoke_var = ttk.StringVar(value="never smoked")

# Form Layout
fields = [
    ("Gender", gender_var, ["Male", "Female"]),
    ("Age", age_var),
    ("Hypertension", hypertension_var, ["Yes", "No"]),
    ("Heart Disease", heart_var, ["Yes", "No"]),
    ("Ever Married", married_var, ["Yes", "No"]),
    ("Work Type", work_var, ["Private", "Self-employed", "Govt_job", "Children", "Never_worked"]),
    ("Residence Type", residence_var, ["Urban", "Rural"]),
    ("Avg Glucose Level", glucose_var),
    ("BMI", bmi_var),
    ("Smoking Status", smoke_var, ["formerly smoked", "never smoked", "smokes", "Unknown"])
]

for i, field in enumerate(fields):
    label = ttk.Label(frame, text=field[0], font=font_large)
    label.grid(row=i, column=0, padx=10, pady=6, sticky=W)

    if len(field) == 3:
        box = ttk.Combobox(frame, textvariable=field[1], values=field[2], width=25)
        box.grid(row=i, column=1, padx=10, pady=6)
    else:
        entry = ttk.Entry(frame, textvariable=field[1], width=28)
        entry.grid(row=i, column=1, padx=10, pady=6)

# Predict Button
ttk.Button(app, text="Predict Stroke Risk", bootstyle=PRIMARY, command=predict_stroke).pack(pady=15)

# Result Label
result_label = ttk.Label(app, text="", font=("Segoe UI", 14, "bold"))
result_label.pack(pady=10)

app.mainloop()
