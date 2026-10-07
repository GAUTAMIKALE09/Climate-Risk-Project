from flask import Flask, request, jsonify, render_template
import pandas as pd
import joblib

app = Flask(__name__)

# Load model and feature columns
model = joblib.load("climate_model.pkl")
feature_columns = joblib.load("feature_columns.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json()

        input_data = pd.DataFrame([{
            "Temperature_Max (°C)": float(data["temperature_max"]),
            "Temperature_Min (°C)": float(data["temperature_min"]),
            "Temperature_Avg (°C)": float(data["temperature_avg"]),
            "Humidity (%)": float(data["humidity"]),
            "Rainfall (mm)": float(data["rainfall"]),
            "Wind_Speed (km/h)": float(data["wind_speed"]),
            "AQI": float(data["aqi"]),
            "Pressure (hPa)": float(data["pressure"]),
            "Cloud_Cover (%)": float(data["cloud_cover"])
        }])

        # Keep exact feature order
        input_data = input_data[feature_columns]

        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]
        confidence = max(probabilities) * 100

        return jsonify({
            "risk_category": prediction,
            "confidence": round(confidence, 2)
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500


if __name__ == "__main__":
    app.run(debug=True)