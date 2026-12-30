"""
Mental Health Score Predictor - FastAPI Backend Application with Embedded Frontend UI
=====================================================================================
Features:
- Light Pink & Mint Green Color Theme
- Model Accuracy & Architecture Modal Section
- Predicts Student Mental Health Score via ML Pipeline (Random Forest)
"""

import os
import joblib
import pandas as pd
import numpy as np
from contextlib import asynccontextmanager
from typing import List
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

# Constants & Configuration
TOP_COUNTRIES = ['India', 'USA', 'Canada', 'Australia', 'UK', 'Germany', 'Mexico', 'Turkey', 'France', 'Spain']
MODEL_PATH = os.getenv("MODEL_PATH", "Mental_Health_Model.pkl")

ml_pipeline = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global ml_pipeline
    search_paths = [
        MODEL_PATH,
        os.path.join(os.path.dirname(__file__), "Mental_Health_Model.pkl"),
    ]
    for path in search_paths:
        if os.path.exists(path):
            try:
                ml_pipeline = joblib.load(path)
                print(f"--> Successfully loaded ML model from: {path}")
                break
            except Exception as e:
                print(f"--> Failed loading model from {path}: {e}")
    yield

app = FastAPI(
    title="Student Mental Health Score Predictor",
    version="2.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class StudentData(BaseModel):
    Age: int = Field(..., ge=10, le=100)
    Gender: str
    Country: str
    Academic_Level: str
    Most_Used_Platform: str
    Purpose_Of_Use: str
    Avg_Daily_Usage_Hours: float = Field(..., ge=0.0, le=24.0)
    Daily_Unlocks: int = Field(..., ge=0, le=500)
    Study_Hours: float = Field(..., ge=0.0, le=24.0)
    Physical_Activity_Hours: float = Field(..., ge=0.0, le=24.0)
    Sleep_Hours_Per_Night: float = Field(..., ge=0.0, le=24.0)
    Stress_Level: str

class PredictionResponse(BaseModel):
    predicted_mental_health_score: float
    rounded_score: float
    status_category: str
    risk_level: str
    personalized_advice: List[str]

def generate_insights(score: float, data: StudentData):
    advice = []
    if data.Avg_Daily_Usage_Hours > 4.0:
        advice.append(f"Consider reducing daily social media usage from {data.Avg_Daily_Usage_Hours} hrs/day to under 3 hrs.")
    if data.Sleep_Hours_Per_Night < 7.0:
        advice.append(f"Sleep duration ({data.Sleep_Hours_Per_Night} hrs) is below recommended 7-9 hours.")
    if data.Physical_Activity_Hours < 1.0:
        advice.append("Try adding 30-45 minutes of daily physical exercise to support emotional regulation.")
    if data.Daily_Unlocks > 50:
        advice.append("High phone unlock frequency detected. Set focus intervals during study hours.")
    if data.Stress_Level in ['High', 'Very High']:
        advice.append("Practice stress reduction techniques like structured breaks and deep breathing.")
    if not advice:
        advice.append("Your daily lifestyle habits are well-balanced! Maintain your current sleep and activity routine.")

    if score >= 8.0:
        status_cat, risk = "Optimal Well-being", "Low"
    elif score >= 6.5:
        status_cat, risk = "Good / Stable Well-being", "Moderate"
    elif score >= 5.0:
        status_cat, risk = "Requires Attention", "Elevated"
    else:
        status_cat, risk = "High Stress & Burnout Risk", "Severe"

    return status_cat, risk, advice

@app.post("/predict", response_model=PredictionResponse)
def predict_mental_health(data: StudentData):
    if ml_pipeline is None:
        raise HTTPException(status_code=503, detail="ML Model not loaded. Ensure Mental_Health_Model.pkl exists.")
    
    try:
        grouped_country = data.Country if data.Country in TOP_COUNTRIES else 'Other'
        input_dict = {
            'Study_Hours': data.Study_Hours,
            'Age': data.Age,
            'Avg_Daily_Usage_Hours': data.Avg_Daily_Usage_Hours,
            'Daily_Unlocks': data.Daily_Unlocks,
            'Physical_Activity_Hours': data.Physical_Activity_Hours,
            'Sleep_Hours_Per_Night': data.Sleep_Hours_Per_Night,
            'Stress_Level': data.Stress_Level,
            'Gender': data.Gender,
            'grouped_country': grouped_country,
            'Purpose_Of_Use': data.Purpose_Of_Use,
            'Academic_Level': data.Academic_Level,
            'Most_Used_Platform': data.Most_Used_Platform
        }
        input_df = pd.DataFrame([input_dict])
        raw_score = float(ml_pipeline.predict(input_df)[0])
        score = float(np.clip(raw_score, 1.0, 10.0))
        rounded_val = round(score, 2)
        status_cat, risk, advice_list = generate_insights(score, data)

        return PredictionResponse(
            predicted_mental_health_score=score,
            rounded_score=rounded_val,
            status_category=status_cat,
            risk_level=risk,
            personalized_advice=advice_list
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/", response_class=HTMLResponse)
def serve_ui():
    html_content = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Mental Health Predictor</title>
  <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg-gradient: linear-gradient(135deg, #FFF0F5 0%, #E8F5E9 100%);
      --pink-primary: #F06292;
      --pink-soft: #FCE4EC;
      --pink-dark: #D81B60;
      --green-primary: #4CAF50;
      --green-soft: #E8F5E9;
      --green-dark: #2E7D32;
      --text-dark: #2C3E50;
      --text-muted: #6C757D;
      --card-bg: rgba(255, 255, 255, 0.94);
      --shadow: 0 10px 30px rgba(240, 98, 146, 0.12);
    }
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Plus Jakarta Sans', sans-serif; }
    body { background: var(--bg-gradient); min-height: 100vh; color: var(--text-dark); padding: 2rem 1rem; }
    .container { max-width: 960px; margin: 0 auto; }
    header { text-align: center; margin-bottom: 2rem; position: relative; }
    h1 { font-size: 2.3rem; font-weight: 700; background: linear-gradient(45deg, var(--pink-dark), var(--green-dark)); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 0.5rem; }
    p.subtitle { color: var(--text-muted); font-size: 1rem; }
    
    .top-actions { display: flex; justify-content: flex-end; margin-bottom: 1rem; }
    .btn-accuracy { background: var(--green-soft); color: var(--green-dark); border: 1.5px solid var(--green-primary); padding: 0.5rem 1.2rem; border-radius: 20px; font-size: 0.9rem; font-weight: 600; cursor: pointer; transition: all 0.2s; }
    .btn-accuracy:hover { background: var(--green-primary); color: white; }

    .grid { display: grid; grid-template-columns: 1fr; gap: 2rem; }
    @media (min-width: 768px) { .grid { grid-template-columns: 3fr 2fr; } }

    .card { background: var(--card-bg); backdrop-filter: blur(10px); border-radius: 24px; padding: 2rem; box-shadow: var(--shadow); border: 1px solid rgba(255, 255, 255, 0.8); }
    .form-group { margin-bottom: 1.2rem; }
    label { display: block; font-size: 0.88rem; font-weight: 600; margin-bottom: 0.4rem; color: var(--text-dark); }
    input, select { width: 100%; padding: 0.75rem 1rem; border-radius: 12px; border: 1.5px solid #F8BBD0; font-size: 0.95rem; background: #FFF; transition: border-color 0.2s; }
    input:focus, select:focus { outline: none; border-color: var(--pink-primary); box-shadow: 0 0 0 3px rgba(240, 98, 146, 0.15); }
    .form-row { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }

    .btn-submit { width: 100%; padding: 1rem; border: none; border-radius: 14px; background: linear-gradient(135deg, var(--pink-primary), var(--green-primary)); color: white; font-size: 1.05rem; font-weight: 700; cursor: pointer; transition: transform 0.2s, box-shadow 0.2s; margin-top: 1rem; }
    .btn-submit:hover { transform: translateY(-2px); box-shadow: 0 8px 20px rgba(76, 175, 80, 0.3); }

    .result-box { display: none; text-align: center; }
    .score-badge { width: 130px; height: 130px; border-radius: 50%; background: linear-gradient(135deg, var(--pink-soft), var(--green-soft)); border: 4px solid var(--pink-primary); display: flex; flex-direction: column; align-items: center; justify-content: center; margin: 1.5rem auto; box-shadow: 0 6px 16px rgba(0,0,0,0.06); }
    .score-number { font-size: 2.4rem; font-weight: 800; color: var(--pink-dark); }
    .score-max { font-size: 0.8rem; color: var(--text-muted); }
    
    .status-tag { display: inline-block; padding: 0.4rem 1.2rem; border-radius: 20px; font-weight: 700; font-size: 0.9rem; margin-bottom: 1rem; background: var(--green-soft); color: var(--green-dark); }
    .advice-list { text-align: left; background: #FFF; padding: 1.2rem; border-radius: 16px; border-left: 4px solid var(--pink-primary); font-size: 0.9rem; line-height: 1.5; }
    .advice-list li { margin-bottom: 0.5rem; }

    /* Modal Styling */
    .modal-overlay { display: none; position: fixed; top: 0; left: 0; width: 100%; height: 100%; background: rgba(0,0,0,0.4); backdrop-filter: blur(4px); z-index: 1000; align-items: center; justify-content: center; }
    .modal-card { background: white; width: 90%; max-width: 550px; border-radius: 24px; padding: 2rem; position: relative; box-shadow: 0 20px 40px rgba(0,0,0,0.2); }
    .modal-close { position: absolute; top: 1.2rem; right: 1.5rem; font-size: 1.5rem; cursor: pointer; color: var(--text-muted); }
    .metric-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin-top: 1rem; }
    .metric-item { background: var(--pink-soft); padding: 1rem; border-radius: 14px; text-align: center; }
    .metric-value { font-size: 1.4rem; font-weight: 700; color: var(--pink-dark); }
    .metric-label { font-size: 0.8rem; color: var(--text-dark); font-weight: 500; }
  </style>
</head>
<body>

  <div class="container">
    <div class="top-actions">
      <button class="btn-accuracy" onclick="openModal()">📊 Model Metrics & Accuracy</button>
    </div>

    <header>
      <h1>Student Mental Health Predictor</h1>
      <p class="subtitle">AI-powered insights analyzing lifestyle, academic, and social media habits</p>
    </header>

    <div class="grid">
      <div class="card">
        <form id="predictForm">
          <div class="form-row">
            <div class="form-group">
              <label>Age</label>
              <input type="number" id="Age" value="21" min="10" max="100" required>
            </div>
            <div class="form-group">
              <label>Gender</label>
              <select id="Gender"><option>Male</option><option>Female</option></select>
            </div>
          </div>

          <div class="form-row">
            <div class="form-group">
              <label>Country</label>
              <select id="Country"><option>India</option><option>USA</option><option>Canada</option><option>Australia</option><option>UK</option><option>Germany</option><option>Other</option></select>
            </div>
            <div class="form-group">
              <label>Academic Level</label>
              <select id="Academic_Level"><option>Undergraduate</option><option>Graduate</option><option>High School</option></select>
            </div>
          </div>

          <div class="form-row">
            <div class="form-group">
              <label>Most Used Platform</label>
              <select id="Most_Used_Platform"><option>YouTube</option><option>Instagram</option><option>TikTok</option><option>Snapchat</option><option>LinkedIn</option><option>Twitter</option></select>
            </div>
            <div class="form-group">
              <label>Primary Purpose</label>
              <select id="Purpose_Of_Use"><option>Entertainment</option><option>Education</option><option>Networking</option><option>News</option></select>
            </div>
          </div>

          <div class="form-row">
            <div class="form-group">
              <label>Daily Social Media (hrs)</label>
              <input type="number" id="Avg_Daily_Usage_Hours" step="0.5" value="3.5" required>
            </div>
            <div class="form-group">
              <label>Phone Unlocks / Day</label>
              <input type="number" id="Daily_Unlocks" value="45" required>
            </div>
          </div>

          <div class="form-row">
            <div class="form-group">
              <label>Study Hours / Day</label>
              <input type="number" id="Study_Hours" step="0.5" value="5.0" required>
            </div>
            <div class="form-group">
              <label>Physical Exercise (hrs)</label>
              <input type="number" id="Physical_Activity_Hours" step="0.5" value="1.0" required>
            </div>
          </div>

          <div class="form-row">
            <div class="form-group">
              <label>Sleep Duration (hrs)</label>
              <input type="number" id="Sleep_Hours_Per_Night" step="0.5" value="7.0" required>
            </div>
            <div class="form-group">
              <label>Stress Level</label>
              <select id="Stress_Level"><option>Low</option><option selected>Medium</option><option>High</option><option>Very High</option></select>
            </div>
          </div>

          <button type="submit" class="btn-submit">Calculate Well-being Score</button>
        </form>
      </div>

      <div class="card" style="display:flex; flex-direction:column; justify-content:center;">
        <div id="placeholderResult" style="text-align:center; color: var(--text-muted);">
          <p style="font-size: 2.5rem; margin-bottom: 0.5rem;">🌿</p>
          <p>Fill in your daily habits and click <b>Calculate</b> to generate your prediction score.</p>
        </div>

        <div id="resultBox" class="result-box">
          <span id="statusTag" class="status-tag">Stable Well-being</span>
          <div class="score-badge">
            <span id="scoreNumber" class="score-number">7.8</span>
            <span class="score-max">out of 10</span>
          </div>
          <h4 style="margin-bottom: 0.8rem; font-weight:700;">Personalized Recommendations</h4>
          <ul id="adviceList" class="advice-list"></ul>
        </div>
      </div>
    </div>
  </div>

  <!-- Accuracy Modal -->
  <div id="accuracyModal" class="modal-overlay">
    <div class="modal-card">
      <span class="modal-close" onclick="closeModal()">&times;</span>
      <h3 style="color: var(--pink-dark); margin-bottom: 0.5rem;">Model Performance & Accuracy</h3>
      <p style="font-size: 0.88rem; color: var(--text-muted);">Trained on 5,000 student entries using advanced Column Transformers and tuned Random Forest Regression.</p>
      
      <div class="metric-grid">
        <div class="metric-item">
          <div class="metric-value">0.8817</div>
          <div class="metric-label">Testing R² Score</div>
        </div>
        <div class="metric-item" style="background: var(--green-soft);">
          <div class="metric-value" style="color: var(--green-dark);">0.3395</div>
          <div class="metric-label">Mean Absolute Error (MAE)</div>
        </div>
        <div class="metric-item" style="background: var(--green-soft);">
          <div class="metric-value" style="color: var(--green-dark);">0.4522</div>
          <div class="metric-label">Root Mean Sq. Error (RMSE)</div>
        </div>
        <div class="metric-item">
          <div class="metric-value">100 Trees</div>
          <div class="metric-label">Random Forest Estimators</div>
        </div>
      </div>
    </div>
  </div>

  <script>
    function openModal() { document.getElementById('accuracyModal').style.display = 'flex'; }
    function closeModal() { document.getElementById('accuracyModal').style.display = 'none'; }

    document.getElementById('predictForm').addEventListener('submit', async function(e) {
      e.preventDefault();
      
      const payload = {
        Age: parseInt(document.getElementById('Age').value),
        Gender: document.getElementById('Gender').value,
        Country: document.getElementById('Country').value,
        Academic_Level: document.getElementById('Academic_Level').value,
        Most_Used_Platform: document.getElementById('Most_Used_Platform').value,
        Purpose_Of_Use: document.getElementById('Purpose_Of_Use').value,
        Avg_Daily_Usage_Hours: parseFloat(document.getElementById('Avg_Daily_Usage_Hours').value),
        Daily_Unlocks: parseInt(document.getElementById('Daily_Unlocks').value),
        Study_Hours: parseFloat(document.getElementById('Study_Hours').value),
        Physical_Activity_Hours: parseFloat(document.getElementById('Physical_Activity_Hours').value),
        Sleep_Hours_Per_Night: parseFloat(document.getElementById('Sleep_Hours_Per_Night').value),
        Stress_Level: document.getElementById('Stress_Level').value
      };

      try {
        const response = await fetch('/predict', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });

        if (!response.ok) throw new Error('Prediction API failed');
        const resData = await response.json();

        document.getElementById('placeholderResult').style.display = 'none';
        document.getElementById('resultBox').style.display = 'block';

        document.getElementById('scoreNumber').innerText = resData.rounded_score.toFixed(2);
        document.getElementById('statusTag').innerText = resData.status_category + " (" + resData.risk_level + " Risk)";

        const adviceUl = document.getElementById('adviceList');
        adviceUl.innerHTML = '';
        resData.personalized_advice.forEach(item => {
          const li = document.createElement('li');
          li.innerText = item;
          adviceUl.appendChild(li);
        });
      } catch (err) {
        alert("Error predicting score: " + err.message);
      }
    });
  </script>
</body>
</html>"""
    return HTMLResponse(content=html_content)
