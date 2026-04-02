# Bank Marketing Prediction API

A real-time machine learning API that predicts whether a bank customer will subscribe to a term deposit, based on the UCI Bank Marketing Dataset.

## Model
- **Algorithm**: XGBoost Classifier
- **Dataset**: UCI Bank Marketing Dataset (41,188 records)
- **Key Metrics**: Recall and ROC-AUC

## Tech Stack
- **API Framework**: FastAPI
- **Containerization**: Docker + Docker Compose
- **Monitoring**: Prometheus + Grafana

## Project Structure
```
realtime_ml_api/
├── main.py              # FastAPI application
├── models/              # Trained ML model
├── Dockerfile           # Container definition
├── docker-compose.yml   # Multi-service setup
├── prometheus.yml       # Prometheus configuration
└── requirements.txt     # Python dependencies
```

## How to Run

### Prerequisites
- Docker Desktop installed and running

### Start all services
```bash
docker compose up --build -d
```

### Stop all services
```bash
docker compose down
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Health check |
| `/predict` | POST | Get prediction |
| `/metrics` | GET | Prometheus metrics |
| `/docs` | GET | Interactive API documentation |

## API Documentation
Access the interactive documentation at:
```
http://localhost:8000/docs
```

## Monitoring
Access the Grafana dashboard at:
```
http://localhost:3000
```
- Default login: admin / admin
- Data source: Prometheus (http://prometheus:9090)

## Example Request
```bash
curl -X 'POST' \
  'http://127.0.0.1:8000/predict' \
  -H 'Content-Type: application/json' \
  -d '{
    "age": 35,
    "job": "management",
    "marital": "married",
    "education": "tertiary",
    "default": "no",
    "housing": "yes",
    "loan": "no",
    "contact": "cellular",
    "month": "may",
    "day_of_week": "mon",
    "campaign": 2,
    "pdays": 999,
    "previous": 0,
    "poutcome": "nonexistent",
    "emp_var_rate": -1.8,
    "cons_price_idx": 92.893,
    "cons_conf_idx": -46.2,
    "euribor3m": 1.299,
    "nr_employed": 5099.1
  }'
```

## Example Response
```json
{
  "prediction": 1,
  "label": "yes",
  "probability": 0.6851
}
```
