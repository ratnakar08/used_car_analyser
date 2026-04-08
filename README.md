# 🚗 Used Car Price Analysis and Best Car Recommendation System

A full-stack, machine learning powered web application designed to help buyers and sellers estimate fair car values and discover top-value vehicles.

## 🌟 Key Features
- **Price Predictor:** Get robust estimates using a tuned Random Forest Regressor hitting **~97% R² accuracy**.
- **Smart Recommendations:** Uses a custom Value-Score algorithm to find the top 5 highest value used cars on the market.
- **Data Insights:** Integrated Chart.js visualizations covering depreciation trends and fuel preferences.
- **Premium Interface:** A visually striking, glassmorphism UI built with modern HTML/CSS.

## 📁 Repository Structure
```text
used_car_analyzer/
├── data/
│   └── car_dataset.csv          <- Synthesized dataset (500+ records)
├── model/
│   ├── rf_model.pkl             <- Random Forest Regressor
│   ├── encoders.pkl             <- Label encoders for text data
│   └── metrics.pkl              <- Evaluation metrics payload
├── static/
│   └── style.css                <- Custom stylesheets
├── templates/
│   └── index.html               <- Frontend templates
├── app.py                       <- Flask Application Server
├── model_training.py            <- Data generation and ML pipeline
├── requirements.txt             <- Project dependencies
└── README.md                    <- Setup details
```

## 🚀 Setup & Execution

### 1. Navigation
Open your terminal and enter the directory:
```bash
cd used_car_analyzer
```

### 2. Dependencies
Install the required Python modules. We've included `gunicorn` for simple cloud deployment:
```bash
pip install -r requirements.txt
```

### 3. (Optional) Run ML Pipeline
If you would like to test the data synthesis yourself, or retrain the models:
```bash
python3 model_training.py
```

### 4. Boot the Web Service
Start the Flask application (Runs on port 5001):
```bash
python3 app.py
```
Visit `http://127.0.0.1:5001` in your browser.

## 📦 Deployment (Render / Railway)
To deploy this project:
1. Push this folder to a GitHub repository.
2. Link the repository to your Render or Railway dashboard.
3. Configure the Start Command: `gunicorn app:app --bind 0.0.0.0:$PORT`
4. The service will naturally build and deploy via the `requirements.txt` file.
