# VERTEX: Customer Churn Prediction for SaaS

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Ensemble machine learning system for predicting customer churn in SaaS businesses, enabling proactive retention interventions and revenue protection.

## Key Results

| Metric | Value |
|--------|-------|
| AUC-ROC | 0.91 |
| Precision | 0.85 |
| Key Finding | Login trend is the #1 predictor of churn |

## Dataset

`customer_churn.csv` contains 20,000 SaaS customers with 32 features:
- Demographics: industry, company_size, region
- Subscription: plan_type, contract_length_months, monthly_revenue
- Engagement: logins_last_30d, logins_last_90d, features_used, api_calls
- Support: support_tickets_total, support_tickets_last_90d, avg_ticket_resolution_hours
- Satisfaction: nps_score, csat_score
- Health: seat_utilisation, feature_adoption, login_trend
- Target: churned (0/1)

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```python
from src.data_processor import DataProcessor
from src.churn_model import ChurnPredictor

processor = DataProcessor('data/customer_churn.csv')
df = processor.load_data()
df = processor.create_features(df)

model = ChurnPredictor()
model.build_ensemble()
model.train(X_train, y_train)
churn_probs = model.predict_proba(X_test)
```

## License

MIT License
