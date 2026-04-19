# Rumour Detection System

## Overview
This project classifies a user-provided claim as likely rumor or likely true using:

- A retrained Logistic Regression + TF-IDF text model.
- Google Fact Check API evidence (when API key is configured).
- Web search evidence from DuckDuckGo.
- A score-fusion step that outputs transparent metrics instead of only a label.

The app is implemented with Flask and renders metric-backed results in the browser.

## Current Project Structure
```
Rumour-Detection-System/
├── app.py
├── train_model.py
├── requirements.txt
├── dataset.csv
├── naive_bayes_model.pkl
├── tfidf_vectorizer.pkl
├── model_metadata.json
├── rumour.ipynb
├── templates/
│   ├── index.html
│   └── result.html
└── README.md
```

## Setup

### 1) Create and activate virtual environment
```bash
python -m venv .venv
source .venv/bin/activate
```

### 2) Install dependencies
```bash
pip install -r requirements.txt
```

### 3) (Optional but recommended) Configure fact-check API
```bash
export GOOGLE_FACT_CHECK_API_KEY="your_api_key_here"
```

If this variable is not set, the app still runs and uses model + web search evidence only.

## Retrain Model
Run:
```bash
python train_model.py
```

This script:
- cleans and vectorizes the dataset,
- trains a class-balanced Logistic Regression model,
- tunes decision threshold for stronger rumor recall,
- saves model and vectorizer artifacts,
- writes training metrics to `model_metadata.json`.

## Run Web App
```bash
python app.py
```

Open `http://127.0.0.1:5000/`.

If port 5000 is in use on macOS (AirPlay conflict), run on another port:
```bash
python -c "from app import app; app.run(host='127.0.0.1', port=5001, debug=False)"
```

## Output Metrics (Result Page)
The result page now shows:

- One deterministic final prediction label (`Rumor` or `True News`).
- Model rumor/true probability.
- Fact-check consensus probabilities (true vs false).
- Web evidence relevance and AI rumor probability per result.
- Final fused truth score, rumor score, and confidence.

## Latest Training Snapshot
From `model_metadata.json`:

- Accuracy: 0.7816
- Rumor precision: 0.5074
- Rumor recall: 0.4618
- Rumor F1: 0.4835
- Decision threshold: 0.2900

This setup intentionally favors high rumor recall to reduce missed rumors.

## Notes
- Exact truth cannot be guaranteed automatically for every claim; outputs are evidence-weighted probabilities.
- Fact-check and web sources can contain conflicting or low-quality information, so manual verification is still recommended for critical decisions.

