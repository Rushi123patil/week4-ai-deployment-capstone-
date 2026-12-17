from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(_name_)

# Load the serialized model
model = joblib.load("housing_model.joblib")

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "online",
        "message": "House Price Prediction API is running. Send POST requests to /predict."
    })

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Expecting JSON with a list of 8 numerical features
        data = request.get_json()
        features = np.array(data["features"]).reshape(1, -1)
        
        prediction = model.predict(features)[0]
        
        return jsonify({
            "predicted_price_in_100k": round(float(prediction), 4)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if _name_ == "_main_":
    app.run(host="0.0.0.0", port=5000, debug=True)
