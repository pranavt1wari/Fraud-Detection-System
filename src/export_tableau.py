import pandas as pd
from train_model import run_training_pipeline

def export_for_tableau(trainer, output_path="data/tableau_export.csv"):
    results = []

    for name, result in trainer.results.items():
        df = trainer.X_test.copy()
        df['actual_fraud'] = trainer.y_test.values
        df['predicted_fraud'] = result['y_pred']
        df['fraud_probability'] = result['y_prob']
        df['model'] = name
        results.append(df)

    export_df = pd.concat(results)
    export_df.to_csv(output_path, index=False)
    print(f"Exported {len(export_df):,} rows to {output_path}")

if __name__ == "__main__":
    trainer = run_training_pipeline()
    export_for_tableau(trainer)