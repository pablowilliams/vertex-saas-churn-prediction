"""Model evaluation for churn prediction"""
import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_curve, classification_report

class Evaluator:
    def __init__(self):
        self.results = {}
        
    def compute_metrics(self, y_true, y_pred, y_prob):
        return {
            'auc_roc': roc_auc_score(y_true, y_prob),
            'classification_report': classification_report(y_true, y_pred, output_dict=True)
        }
    
    def compute_revenue_impact(self, y_prob, monthly_revenue, threshold=0.5):
        at_risk = y_prob > threshold
        revenue_at_risk = monthly_revenue[at_risk].sum()
        return {'total_at_risk': revenue_at_risk, 'accounts_at_risk': at_risk.sum()}
