import numpy as np
import pickle
import pandas as pd
from flask import Flask, request,render_template

app = Flask(__name__)


try:
    model = pickle.load(open('model.pkl', 'rb'))
except FileNotFoundError:
    print("ERROR: The model file 'model.pkl' was not found. Please run Project.py to generate it.")
    model = None

@app.route('/')

def home():
    return render_template('Anemia.html')
@app.route('/predict',methods=['POST'])

def predict():
    if model is None:
        return render_template("Anemia.html", prediction_text="Error: The prediction model is not loaded. Please check the server logs.")

    # Get data from form, using lowercase keys to match HTML
    gender_str = request.form['gender']
    hemoglobin = float(request.form['hemoglobin'])
    mch = float(request.form['mch'])
    mchc = float(request.form['mchc'])
    mcv = float(request.form['mcv'])

    # Convert gender string to numeric value (0 for Female, 1 for Male)
    gender_val = 0 if gender_str == 'Female' else 1

    # Create feature array in the correct order for the model
    features_value = np.array([[gender_val, hemoglobin, mch, mchc, mcv]])
    
    # Create a DataFrame with explicit column names to pass to the model
    feature_cols = ['Gender', 'Hemoglobin', 'MCH', 'MCHC', 'MCV']
    df = pd.DataFrame(features_value, columns=feature_cols)
    print(df)
    
    prediction = model.predict(df)
    print(prediction[0])

    if prediction[0] == 0:
        result = "You don't have Any Anemia Disease"
    else:
        result = "You have Anemia Disease"

    text = "Hence,Based on Calculation:"
    return render_template("Anemia.html", prediction_text=f"{text} {result}")

if __name__ == "__main__":
    app.run(debug=True, port=5000)