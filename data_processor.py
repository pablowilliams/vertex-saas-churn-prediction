"""Data preprocessing for customer churn prediction"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

class DataProcessor:
    def __init__(self, filepath):
        self.filepath = filepath
        self.encoders = {}
        self.scaler = StandardScaler()
        
    def load_data(self):
        df = pd.read_csv(self.filepath)
        return self._preprocess(df)
    
    def _preprocess(self, df):
        categorical_cols = ['plan_type', 'industry', 'company_size', 'region', 'acquisition_channel']
        for col in categorical_cols:
            self.encoders[col] = LabelEncoder()
            df[f'{col}_encoded'] = self.encoders[col].fit_transform(df[col])
        return df
    
    def create_features(self, df):
        df['seat_utilisation'] = df['seats_active'] / df['seats_purchased']
        df['feature_adoption'] = df['features_used'] / df['total_features_available']
        df['login_trend'] = df['logins_last_30d'] * 3 / (df['logins_last_90d'] + 1)
        df['support_intensity'] = df['support_tickets_last_90d'] / (df['tenure_months'] + 1)
        df['engagement_score'] = np.log1p(df['logins_last_30d']) + df['feature_adoption'] * 5
        return df
