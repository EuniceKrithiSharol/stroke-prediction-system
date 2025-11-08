from flask import Flask, request, render_template
import joblib
import pandas as pd

app = Flask(__name__)

# Load model
model = joblib.load("models/stroke_model.pkl")

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        # Collect form data
        data = {
            "gender": request.form["gender"],
            "age": float(request.form["age"]),
            "hypertension": int(request.form["hypertension"]),
            "heart_disease": int(request.form["heart_disease"]),
            "ever_married": request.form["ever_married"],
            "work_type": request.form["work_type"],
            "Residence_type": request.form["residence_type"],
            "avg_glucose_level": float(request.form["glucose"]),
            "bmi": float(request.form["bmi"]),
            "smoking_status": request.form["smoking_status"]
        }
        df = pd.DataFrame([data])
        
        proba = model.predict_proba(df)[:,1][0]
        pred = model.predict(df)[0]
        
        return render_template("index.html",
                               probability=round(proba*100, 2),
                               prediction=pred)
    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
