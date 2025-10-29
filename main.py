from flask import Flask, render_template, request
import pandas as pd
import pickle
import numpy as np

app = Flask(__name__)


# Load your trained model
model = pickle.load(open('GaussianModel .pkl', 'rb'))



@app.route('/')
def home():
    
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
       
       GENDER = int(request.form['GENDER'])
 
        
       AGE = float(request.form['AGE'])
        
       SMOKING = int(request.form['SMOKING'])
       YELLOW_FINGERS = int(request.form['YELLOW_FINGERS'])
       ANXIETY = int(request.form['ANXIETY'])
       PEER_PRESSURE = int(request.form['PEER_PRESSURE'])
       CHRONIC_DISEASE = int(request.form['CHRONIC DISEASE'])
       FATIGUE = int(request.form['FATIGUE '])
       ALLERGY = int(request.form['ALLERGY '])
       WHEEZING = int(request.form['WHEEZING'])
       ALCOHOL_CONSUMING = int(request.form['ALCOHOL CONSUMING'])
       COUGHING = int(request.form['COUGHING'])
       SHORTNESS_OF_BREATH = int(request.form['SHORTNESS OF BREATH'])
       SWALLOWING_DIFFICULTY = int(request.form['SWALLOWING DIFFICULTY'])
       CHEST_PAIN = int(request.form['CHEST PAIN'])
        # Build a DataFrame with numeric values only
       features = pd.DataFrame([[
            GENDER, AGE, SMOKING, YELLOW_FINGERS, ANXIETY, PEER_PRESSURE,
            CHRONIC_DISEASE, FATIGUE, ALLERGY, WHEEZING,
            ALCOHOL_CONSUMING, COUGHING, SHORTNESS_OF_BREATH,
            SWALLOWING_DIFFICULTY, CHEST_PAIN
        ]], columns=[
            'GENDER','AGE', 'SMOKING', 'YELLOW_FINGERS', 'ANXIETY', 'PEER_PRESSURE',
            'CHRONIC DISEASE', 'FATIGUE ', 'ALLERGY ', 'WHEEZING',
            'ALCOHOL CONSUMING', 'COUGHING', 'SHORTNESS OF BREATH',
            'SWALLOWING DIFFICULTY', 'CHEST PAIN'
        ])

        # Ensure everything is numeric
       

        # Make prediction
       prediction = model.predict(features)[0]

        # Convert prediction to readable result
       result = "Yes (Lung Cancer patient)" if prediction == 0 else "No (No Lung cancer detected)"

       return render_template('index.html', prediction=result)

    except Exception as e:
       raise e


if __name__ == '__main__':
    app.run(debug=True)
