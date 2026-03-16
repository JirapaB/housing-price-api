from flask import Flask, request, jsonify
import torch
import torch.nn as nn
import joblib
import numpy as np
import os

app = Flask(__name__)

# Define model structure
class HousingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x)

# Load saved model and scaler
model = HousingModel()
model.load_state_dict(torch.load("housing_model.pth", map_location=torch.device("cpu")))
model.eval()

scaler = joblib.load("scaler.save")

@app.route("/")
def home():
    return "Housing Price Prediction API is running."

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    features = np.array([[
        data["median_income"],
        data["house_age"],
        data["avg_rooms"],
        data["avg_bedrooms"],
        data["population"],
        data["avg_occupancy"],
        data["latitude"],
        data["longitude"]
    ]])

    # Scale features
    features_scaled = scaler.transform(features)
    features_tensor = torch.tensor(features_scaled, dtype=torch.float32)

    # Predict
    with torch.no_grad():
        prediction = model(features_tensor).item()

    # Convert from dataset unit to dollars
    prediction_dollars = round(prediction * 100000, 2)

    return jsonify({
        "predicted_house_value": prediction_dollars
    })

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
