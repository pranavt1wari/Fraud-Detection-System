"""
Exploratory Data Analysis for Credit Card Fraud Detection
Analyzes class imbalance, feature distributions, and anomalies
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Configure plotting
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

def load_data(filepath: str = "data/creditcard.csv") -> pd.DataFrame:
    """Load and perform initial inspection of the dataset."""
    df = pd.read_csv(filepath)
    
    print("=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)
    print(f"Shape: {df.shape[0]:,} transactions, {df.shape[1]} features")
    print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1e6:.2f} MB")
    print(f"\nMissing values: {df.isnull().sum().sum()}")
    print(f"\nData types:\n{df.dtypes.value_counts()}")
    
    return df


def analyze_class_imbalance(df: pd.DataFrame, save_path: str = "reports/figures"):
    """Analyze and visualize the severe class imbalance."""
    Path(save_path).mkdir(parents=True, exist_ok=True)
    
    class_counts = df['Class'].value_counts()
    fraud_rate = class_counts[1] / len(df) * 100
    
    print("\n" + "=" * 60)
    print("CLASS IMBALANCE ANALYSIS")
    print("=" * 60)
    print(f"Legitimate transactions: {class_counts[0]:,} ({100 - fraud_rate:.4f}%)")
    print(f"Fraudulent transactions: {class_counts[1]:,} ({fraud_rate:.4f}%)")
    print(f"Imbalance ratio: 1:{class_counts[0] // class_counts[1]}")
    
    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Bar chart
    colors = ['#2ecc71', '#e74c3c']
    bars = axes[0].bar(['Legitimate', 'Fraud'], class_counts.values, color=colors)
    axes[0].set_ylabel('Number of Transactions', fontsize=12)
    axes[0].set_title('Transaction Class Distribution', fontsize=14, fontweight='bold')
    axes[0].set_yscale('log')
    
    for bar, count in zip(bars, class_counts.values):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.1,
                     f'{count:,}', ha='center', va='bottom', fontsize=11)
    
    # Pie chart
    axes[1].pie(class_counts.values, labels=['Legitimate', 'Fraud'],
                autopct='%1.3f%%', colors=colors, explode=[0, 0.1],
                shadow=True, startangle=90)
    axes[1].set_title('Class Proportion', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f"{save_path}/class_imbalance.png", dpi=150, bbox_inches='tight')
    plt.show()


def analyze_feature_distributions(df: pd.DataFrame, save_path: str = "reports/figures"):
    """Compare feature distributions between fraud and legitimate transactions."""
    Path(save_path).mkdir(parents=True, exist_ok=True)
    
    # Focus on most discriminative features (based on prior research)
    key_features = ['V14', 'V17', 'V12', 'V10', 'V4', 'V11', 'V3', 'Amount']
    
    fig, axes = plt.subplots(2, 4, figsize=(18, 10))
    axes = axes.flatten()
    
    for idx, feature in enumerate(key_features):
        ax = axes[idx]
        
        # Separate by class
        legit = df[df['Class'] == 0][feature]
        fraud = df[df['Class'] == 1][feature]
        
        # Plot distributions
        ax.hist(legit, bins=50, alpha=0.6, label='Legitimate', 
                color='#2ecc71', density=True)
        ax.hist(fraud, bins=50, alpha=0.6, label='Fraud', 
                color='#e74c3c', density=True)
        
        ax.set_title(f'{feature} Distribution', fontsize=12, fontweight='bold')
        ax.set_xlabel(feature)
        ax.set_ylabel('Density')
        ax.legend(loc='upper right')
    
    plt.suptitle('Feature Distributions: Legitimate vs Fraud', 
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(f"{save_path}/feature_distributions.png", dpi=150, bbox_inches='tight')
    plt.show()


def analyze_amount_patterns(df: pd.DataFrame, save_path: str = "reports/figures"):
    """Analyze transaction amount patterns for fraud detection."""
    Path(save_path).mkdir(parents=True, exist_ok=True)
    
    legit = df[df['Class'] == 0]['Amount']
    fraud = df[df['Class'] == 1]['Amount']
    
    print("\n" + "=" * 60)
    print("TRANSACTION AMOUNT ANALYSIS")
    print("=" * 60)
    print(f"\nLegitimate transactions:")
    print(f"  Mean: ${legit.mean():.2f}")
    print(f"  Median: ${legit.median():.2f}")
    print(f"  Max: ${legit.max():.2f}")
    
    print(f"\nFraudulent transactions:")
    print(f"  Mean: ${fraud.mean():.2f}")
    print(f"  Median: ${fraud.median():.2f}")
    print(f"  Max: ${fraud.max():.2f}")
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Box plot comparison
    df_plot = df[['Amount', 'Class']].copy()
    df_plot['Class'] = df_plot['Class'].map({0: 'Legitimate', 1: 'Fraud'})
    
    sns.boxplot(data=df_plot, x='Class', y='Amount', ax=axes[0],
                palette=['#2ecc71', '#e74c3c'])
    axes[0].set_title('Transaction Amount by Class', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Amount ($)')
    
    # Amount distribution (log scale)
    axes[1].hist(legit, bins=100, alpha=0.6, label='Legitimate', color='#2ecc71')
    axes[1].hist(fraud, bins=100, alpha=0.6, label='Fraud', color='#e74c3c')
    axes[1].set_yscale('log')
    axes[1].set_xlabel('Amount ($)')
    axes[1].set_ylabel('Frequency (log)')
    axes[1].set_title('Amount Distribution (Log Scale)', fontsize=14, fontweight='bold')
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(f"{save_path}/amount_analysis.png", dpi=150, bbox_inches='tight')
    plt.show()


def analyze_time_patterns(df: pd.DataFrame, save_path: str = "reports/figures"):
    """Analyze temporal patterns in fraud occurrence."""
    Path(save_path).mkdir(parents=True, exist_ok=True)
    
    # Convert time to hours
    df['Hour'] = (df['Time'] / 3600) % 24
    
    # Calculate fraud rate by hour
    hourly_stats = df.groupby(df['Hour'].astype(int)).agg({
        'Class': ['sum', 'count']
    }).reset_index()
    hourly_stats.columns = ['Hour', 'Fraud_Count', 'Total_Count']
    hourly_stats['Fraud_Rate'] = hourly_stats['Fraud_Count'] / hourly_stats['Total_Count'] * 100
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Transaction volume by hour
    axes[0].bar(hourly_stats['Hour'], hourly_stats['Total_Count'], 
                color='#3498db', alpha=0.7)
    axes[0].set_xlabel('Hour of Day')
    axes[0].set_ylabel('Number of Transactions')
    axes[0].set_title('Transaction Volume by Hour', fontsize=14, fontweight='bold')
    axes[0].set_xticks(range(0, 24, 2))
    
    # Fraud rate by hour
    axes[1].plot(hourly_stats['Hour'], hourly_stats['Fraud_Rate'], 
                 marker='o', color='#e74c3c', linewidth=2, markersize=6)
    axes[1].fill_between(hourly_stats['Hour'], hourly_stats['Fraud_Rate'], 
                         alpha=0.3, color='#e74c3c')
    axes[1].set_xlabel('Hour of Day')
    axes[1].set_ylabel('Fraud Rate (%)')
    axes[1].set_title('Fraud Rate by Hour', fontsize=14, fontweight='bold')
    axes[1].set_xticks(range(0, 24, 2))
    
    plt.tight_layout()
    plt.savefig(f"{save_path}/time_analysis.png", dpi=150, bbox_inches='tight')
    plt.show()


def generate_correlation_heatmap(df: pd.DataFrame, save_path: str = "reports/figures"):
    """Generate correlation heatmap focusing on fraud-correlated features."""
    Path(save_path).mkdir(parents=True, exist_ok=True)
    
    # Calculate correlation with fraud
    correlations = df.corr()['Class'].drop('Class').sort_values()
    
    print("\n" + "=" * 60)
    print("TOP FRAUD-CORRELATED FEATURES")
    print("=" * 60)
    print("\nMost negatively correlated (fraud indicators):")
    print(correlations.head(5).to_string())
    print("\nMost positively correlated:")
    print(correlations.tail(5).to_string())
    
    # Visualize top correlations
    top_features = list(correlations.head(6).index) + list(correlations.tail(6).index)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    corr_subset = df[top_features + ['Class']].corr()
    mask = np.triu(np.ones_like(corr_subset, dtype=bool))
    
    sns.heatmap(corr_subset, mask=mask, annot=True, fmt='.2f', 
                cmap='RdBu_r', center=0, ax=ax,
                square=True, linewidths=0.5)
    ax.set_title('Correlation Heatmap: Top Fraud-Related Features', 
                 fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f"{save_path}/correlation_heatmap.png", dpi=150, bbox_inches='tight')
    plt.show()


def run_full_eda():
    """Execute complete exploratory data analysis."""
    print("\n" + "=" * 60)
    print("CREDIT CARD FRAUD DETECTION - EXPLORATORY DATA ANALYSIS")
    print("=" * 60)
    
    df = load_data()
    analyze_class_imbalance(df)
    analyze_feature_distributions(df)
    analyze_amount_patterns(df)
    analyze_time_patterns(df)
    generate_correlation_heatmap(df)
    
    print("\n" + "=" * 60)
    print("EDA COMPLETE - Figures saved to reports/figures/")
    print("=" * 60)
    
    return df


if __name__ == "__main__":
    run_full_eda()
