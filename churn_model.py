"""Churn prediction model with ensemble methods"""
import numpy as np
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.calibration import CalibratedClassifierCV

class ChurnPredictor:
    def __init__(self):
        self.model = None
        self.calibrated_model = None
        
    def build_ensemble(self):
        xgb = XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05,
                           scale_pos_weight=2.8, random_state=42, eval_metric='auc')
        rf = RandomForestClassifier(n_estimators=200, max_depth=10,
                                   class_weight='balanced', random_state=42)
        self.model = VotingClassifier(
            estimators=[('xgb', xgb), ('rf', rf)],
            voting='soft', weights=[0.6, 0.4])
        return self
    
    def train(self, X, y):
        self.model.fit(X, y)
        return self
    
    def calibrate(self, X, y):
        self.calibrated_model = CalibratedClassifierCV(self.model, method='isotonic', cv='prefit')
        self.calibrated_model.fit(X, y)
        return self
    
    def predict_proba(self, X):
        if self.calibrated_model:
            return self.calibrated_model.predict_proba(X)[:, 1]
        return self.model.predict_proba(X)[:, 1]
