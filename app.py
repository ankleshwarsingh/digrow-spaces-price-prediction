from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import pickle

app = Flask(__name__)
CORS(app)

# Load trained models
with open("plot_model.pkl","rb") as f:
    plot_model = pickle.load(f)

with open("house_model.pkl","rb") as f:
    house_model = pickle.load(f)

# Facing mapping
facing_map = {
    'North': 1.0, 'South': 0.5, 'East': 0.8, 'West': 0.7,
    'North-East': 0.9, 'North-West': 0.85, 'South-East': 0.6, 'South-West': 0.55
}

# Highway distances to predict automatically
highway_options = [100, 500, 1000, 1500]

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    
    try:
        prop_type = data['Property_Type']
        base_input = {
            "City": data["City"],
            "Area": data["Area"],
            "Property_Type": prop_type,
            "Size_sqft": float(data["Size_sqft"]),
            "Bedrooms": int(data.get("Bedrooms",0)),
            "Bathrooms": int(data.get("Bathrooms",0)),
            "Age_Years": int(data.get("Age_Years",0)),
            "Facing_num": facing_map[data["Facing"]]
        }
        
        predictions = {}
        for dist in highway_options:
            test_input = base_input.copy()
            test_input["Highway_Distance_m_num"] = dist
            df = pd.DataFrame([test_input])
            
            if prop_type == "Plot":
                price = plot_model.predict(df)[0]
            else:
                price = house_model.predict(df)[0]
            
            predictions[dist] = round(float(price),2)
        
        return jsonify({"predicted_prices": predictions})
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
