"""
Model Training Pipeline for Credit Card Fraud Detection
Implements Logistic Regression and Random Forest with SMOTE
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_curve, average_precision_score, roc_curve
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

import matplotlib.pyplot as plt
import seaborn as sns


class FraudDetectionTrainer:
    """End-to-end training pipeline for fraud detection models."""
    
    def __init__(self, data_path: str = "data/creditcard.csv"):
        self.data_path = data_path
        self.models = {}
        self.results = {}
        self.scaler = RobustScaler()
        
    def load_and_prepare_data(self, test_size: float = 0.2):
        """Load data and create train/test splits."""
        print("Loading and preparing data...")
        
        df = pd.read_csv(self.data_path)
        
        # Drop Time, keep Amount (will be scaled)
        X = df.drop(['Class', 'Time'], axis=1)
        y = df['Class']
        
        # Stratified split to preserve class distribution
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Scale Amount feature
        self.X_train['Amount'] = self.scaler.fit_transform(
            self.X_train[['Amount']]
        )
        self.X_test['Amount'] = self.scaler.transform(
            self.X_test[['Amount']]
        )
        
        print(f"Training set: {len(self.X_train):,} samples")
        print(f"Test set: {len(self.X_test):,} samples")
        print(f"Fraud in training: {self.y_train.sum()} ({self.y_train.mean()*100:.3f}%)")
        print(f"Fraud in test: {self.y_test.sum()} ({self.y_test.mean()*100:.3f}%)")
        
        return self
    
    def train_logistic_regression(self):
        """Train Logistic Regression with SMOTE."""
        print("\n" + "-" * 50)
        print("Training Logistic Regression with SMOTE...")
        
        pipeline = ImbPipeline([
            ('smote', SMOTE(random_state=42, sampling_strategy=0.5)),
            ('classifier', LogisticRegression(
                class_weight='balanced',
                max_iter=1000,
                random_state=42,
                solver='lbfgs',
                n_jobs=-1
            ))
        ])
        
        pipeline.fit(self.X_train, self.y_train)
        self.models['logistic_regression'] = pipeline
        
        # Evaluate
        y_pred = pipeline.predict(self.X_test)
        y_prob = pipeline.predict_proba(self.X_test)[:, 1]
        
        self.results['logistic_regression'] = {
            'y_pred': y_pred,
            'y_prob': y_prob,
            'roc_auc': roc_auc_score(self.y_test, y_prob),
            'avg_precision': average_precision_score(self.y_test, y_prob)
        }
        
        print(f"ROC-AUC: {self.results['logistic_regression']['roc_auc']:.4f}")
        print(f"Average Precision: {self.results['logistic_regression']['avg_precision']:.4f}")
        
        return self
    
    def train_random_forest(self):
        """Train Random Forest with SMOTE."""
        print("\n" + "-" * 50)
        print("Training Random Forest with SMOTE...")
        
        pipeline = ImbPipeline([
            ('smote', SMOTE(random_state=42, sampling_strategy=0.5)),
            ('classifier', RandomForestClassifier(
                n_estimators=100,
                max_depth=12,
                min_samples_split=10,
                min_samples_leaf=4,
                class_weight='balanced_subsample',
                random_state=42,
                n_jobs=-1
            ))
        ])
        
        pipeline.fit(self.X_train, self.y_train)
        self.models['random_forest'] = pipeline
        
        # Evaluate
        y_pred = pipeline.predict(self.X_test)
        y_prob = pipeline.predict_proba(self.X_test)[:, 1]
        
        self.results['random_forest'] = {
            'y_pred': y_pred,
            'y_prob': y_prob,
            'roc_auc': roc_auc_score(self.y_test, y_prob),
            'avg_precision': average_precision_score(self.y_test, y_prob)
        }
        
        print(f"ROC-AUC: {self.results['random_forest']['roc_auc']:.4f}")
        print(f"Average Precision: {self.results['random_forest']['avg_precision']:.4f}")
        
        return self
    
    def compare_models(self, save_path: str = "reports/figures"):
        """Generate comparison visualizations."""
        Path(save_path).mkdir(parents=True, exist_ok=True)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        colors = {'logistic_regression': '#3498db', 'random_forest': '#2ecc71'}
        labels = {'logistic_regression': 'Logistic Regression', 'random_forest': 'Random Forest'}
        
        # ROC Curves
        ax = axes[0, 0]
        for name, result in self.results.items():
            fpr, tpr, _ = roc_curve(self.y_test, result['y_prob'])
            ax.plot(fpr, tpr, color=colors[name], lw=2,
                   label=f"{labels[name]} (AUC={result['roc_auc']:.3f})")
        ax.plot([0, 1], [0, 1], 'k--', lw=1)
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curve Comparison', fontsize=14, fontweight='bold')
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)
        
        # Precision-Recall Curves
        ax = axes[0, 1]
        for name, result in self.results.items():
            precision, recall, _ = precision_recall_curve(self.y_test, result['y_prob'])
            ax.plot(recall, precision, color=colors[name], lw=2,
                   label=f"{labels[name]} (AP={result['avg_precision']:.3f})")
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title('Precision-Recall Curve Comparison', fontsize=14, fontweight='bold')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        
        # Confusion Matrices
        for idx, (name, result) in enumerate(self.results.items()):
            ax = axes[1, idx]
            cm = confusion_matrix(self.y_test, result['y_pred'])
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                       xticklabels=['Legitimate', 'Fraud'],
                       yticklabels=['Legitimate', 'Fraud'])
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')
            ax.set_title(f'{labels[name]} Confusion Matrix', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(f"{save_path}/model_comparison.png", dpi=150, bbox_inches='tight')
        plt.show()
        
        # Print detailed reports
        print("\n" + "=" * 60)
        print("DETAILED CLASSIFICATION REPORTS")
        print("=" * 60)
        
        for name, result in self.results.items():
            print(f"\n{labels[name]}:")
            print("-" * 40)
            print(classification_report(self.y_test, result['y_pred'],
                                       target_names=['Legitimate', 'Fraud']))
    
    def get_feature_importance(self, save_path: str = "reports/figures"):
        """Extract and visualize feature importance from Random Forest."""
        if 'random_forest' not in self.models:
            print("Train Random Forest first!")
            return
        
        Path(save_path).mkdir(parents=True, exist_ok=True)
        
        rf_model = self.models['random_forest'].named_steps['classifier']
        importance = pd.DataFrame({
            'feature': self.X_train.columns,
            'importance': rf_model.feature_importances_
        }).sort_values('importance', ascending=True)
        
        # Plot top 15 features
        fig, ax = plt.subplots(figsize=(10, 8))
        
        top_features = importance.tail(15)
        bars = ax.barh(top_features['feature'], top_features['importance'], color='#3498db')
        ax.set_xlabel('Feature Importance')
        ax.set_title('Top 15 Features for Fraud Detection', fontsize=14, fontweight='bold')
        
        for bar in bars:
            width = bar.get_width()
            ax.text(width + 0.002, bar.get_y() + bar.get_height()/2,
                   f'{width:.3f}', va='center', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(f"{save_path}/feature_importance.png", dpi=150, bbox_inches='tight')
        plt.show()
        
        return importance
    
    def save_best_model(self, model_path: str = "models"):
        """Save the best performing model."""
        Path(model_path).mkdir(parents=True, exist_ok=True)
        
        # Select best model by ROC-AUC
        best_name = max(self.results, key=lambda x: self.results[x]['roc_auc'])
        best_model = self.models[best_name]
        
        # Save model and scaler
        joblib.dump(best_model, f"{model_path}/fraud_model.pkl")
        joblib.dump(self.scaler, f"{model_path}/scaler.pkl")
        joblib.dump(list(self.X_train.columns), f"{model_path}/feature_names.pkl")
        
        print(f"\nBest model ({best_name}) saved to {model_path}/")
        print(f"ROC-AUC: {self.results[best_name]['roc_auc']:.4f}")
        
        return best_name


def run_training_pipeline():
    """Execute the complete training pipeline."""
    print("\n" + "=" * 60)
    print("CREDIT CARD FRAUD DETECTION - MODEL TRAINING")
    print("=" * 60)
    
    trainer = FraudDetectionTrainer()
    
    trainer.load_and_prepare_data()
    trainer.train_logistic_regression()
    trainer.train_random_forest()
    trainer.compare_models()
    trainer.get_feature_importance()
    best_model = trainer.save_best_model()
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    
    return trainer


if __name__ == "__main__":
    run_training_pipeline()
