# EPIDASH — Disease Surveillance, Prediction and Analytics

A beginner-friendly, advanced-level academic web-app prototype.

## Features
- Interactive disease and district filters
- Surveillance KPIs and time-series charts
- Disease distribution analysis
- Baseline Random Forest forecasting model
- Rule-based unusual-increase screening alerts
- Included synthetic dataset (2024–2025)

## Important
This package uses **synthetic demonstration data only**. It is not connected to official health systems, does not diagnose individuals, and does not confirm outbreaks. Any real deployment requires authorized, de-identified data, privacy/security review, epidemiologist oversight, and validation.

## Run on Windows
1. Install Python 3.10 or newer.
2. Extract this folder.
3. Open a terminal in the `EPIDASH_Project` folder.
4. Create a virtual environment:
   ```powershell
   python -m venv venv
   ```
5. Activate it:
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```
6. Install packages:
   ```powershell
   pip install -r requirements.txt
   ```
7. Start the app:
   ```powershell
   streamlit run app.py
   ```
8. Open the local address shown in the terminal (usually http://localhost:8501).

## Project structure
```text
EPIDASH_Project/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   └── synthetic_surveillance.csv
└── models/
```

## Suggested next development phases
1. Add secure user login and role-based access.
2. Add validated CSV upload and data-quality checks.
3. Add district boundary maps using approved geographic data.
4. Add a time-series model comparison (baseline vs. Prophet/ARIMA/LSTM).
5. Add explainable alert reasons and human review workflow.
6. Add FastAPI backend, PostgreSQL database, audit logs, and deployment.
