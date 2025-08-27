# scripts/feature_engineering.py

import pandas as pd

def add_engineered_features(df):
    # 1. Tenure Category (Short: <=3, Mid: 4–7, Long: >7 years)
    df['TenureCategory'] = pd.cut(df['YearsAtCompany'],
                                  bins=[-1, 3, 7, float('inf')],
                                  labels=['Short', 'Mid', 'Long'])

    # 2. Engagement Score (mean of satisfaction-related features)
    satisfaction_cols = ['JobSatisfaction', 'WorkLifeBalance',
                         'EnvironmentSatisfaction', 'RelationshipSatisfaction']
    df['EngagementScore'] = df[satisfaction_cols].mean(axis=1)

    # 3. Performance Banding (Low, Medium, High)
    df['PerformanceBand'] = pd.cut(df['PerformanceRating'],
                                   bins=[0, 2, 3, 4],
                                   labels=['Low', 'Medium', 'High'])

    return df
