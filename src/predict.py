"""
Prediction utilities for fraud detection
"""

import joblib
import pandas as pd
import numpy as np
from pathlib import Path


class FraudPredictor:
    """Load trained model and make predictions."""
    
    def __init__(self, model_path: str = "models"):
        self.model = joblib.load(f"{model_path}/fraud_model.pkl")
        self.scaler = joblib.load(f"{model_path}/scaler.pkl")
        self.feature_names = joblib.load(f"{model_path}/feature_names.pkl")
    
    def predict(self, transaction: dict) -> dict:
        """
        Predict fraud probability for a single transaction.
        
        Args:
            transaction: Dict with V1-V28 and Amount
            
        Returns:
            Dict with prediction, probability, and risk level
        """
        # Create DataFrame
        df = pd.DataFrame([transaction])
        
        # Ensure correct feature order
        df = df[self.feature_names]
        
        # Scale Amount
        df['Amount'] = self.scaler.transform(df[['Amount']])
        
        # Predict
        prob = self.model.predict_proba(df)[0, 1]
        pred = int(prob > 0.5)
        
        # Determine risk level
        if prob < 0.3:
            risk = "LOW"
        elif prob < 0.7:
            risk = "MEDIUM"
        else:
            risk = "HIGH"
        
        return {
            'is_fraud': bool(pred),
            'fraud_probability': float(prob),
            'risk_level': risk,
            'confidence': float(max(prob, 1 - prob))
        }
    
    def predict_batch(self, transactions: pd.DataFrame) -> pd.DataFrame:
        """Predict fraud for multiple transactions."""
        df = transactions.copy()
        
        # Ensure correct features
        df = df[self.feature_names]
        df['Amount'] = self.scaler.transform(df[['Amount']])
        
        # Predict
        probs = self.model.predict_proba(df)[:, 1]
        
        results = pd.DataFrame({
            'fraud_probability': probs,
            'is_fraud': probs > 0.5,
            'risk_level': pd.cut(probs, bins=[0, 0.3, 0.7, 1.0],
                                 labels=['LOW', 'MEDIUM', 'HIGH'])
        })
        
        return results


if __name__ == "__main__":
    # Test with sample transaction
    predictor = FraudPredictor()
    
    # Sample transaction (random values)
    sample = {f'V{i}': np.random.randn() for i in range(1, 29)}
    sample['Amount'] = 150.0
    
    result = predictor.predict(sample)
    print("Sample prediction:")
    print(result)
