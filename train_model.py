import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import pickle

# LOAD DATA
data = pd.read_csv("stroke-data.csv")

# BASIC CLEANING (remove missing values)
data = data.dropna()

# SEPARATE FEATURES & TARGET
X = data.drop("stroke", axis=1)
y = data["stroke"]

# SAVE COLUMN NAMES FOR UI PROCESSING
model_columns = list(X.columns)
pickle.dump(model_columns, open("model_columns.sav", "wb"))

# SCALE NUMERICAL DATA
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# TRAIN / TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# TRAIN MODEL
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# SAVE TRAINED MODEL
pickle.dump(model, open("stroke_model.sav", "wb"))

print("✅ Model and model_columns saved successfully!")

