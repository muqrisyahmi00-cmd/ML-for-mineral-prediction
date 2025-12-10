import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# --- Setup paths and output directory ---
output_dir = r'C:\Users\muqri\Documents\Justi\Muqri Research\Python Project\Results'
os.makedirs(output_dir, exist_ok=True)

model_path = os.path.join(output_dir, 'xgb_multioutput_model.pkl')
new_data_path = r'C:\Users\muqri\Documents\Justi\Muqri Research\Python Project\Data\Serantau-1_Serantau1 Mineral Composition Result.xlsx'
prediction_output_path = os.path.join(output_dir, 'Serantau-1_Serantau1_Prediction.xlsx')


# --- 1. Load trained model ---
best_model = joblib.load(model_path)

# --- 1.5 Set default font sizes for plots ---
plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12
})


# --- 2. Load new dataset ---
new_data = pd.read_excel(new_data_path, engine='openpyxl')

# Check required input columns
required_features = ['RHOB', 'NPHI', 'DTC']
for feat in required_features:
    if feat not in new_data.columns:
        raise ValueError(f"Required feature '{feat}' not found in new data.")


# --- 3. Predict ---
X_new = new_data[required_features]
predictions = best_model.predict(X_new)

mineral_names = ['Quartz', 'Calcite', 'Dolomite', 'Kaolinite', 'Montmorillonite', 'Illite', 'Chlorite']
pred_cols = [m + '_Predicted' for m in mineral_names]
pred_df = pd.DataFrame(predictions, columns=pred_cols)


# --- 4. Clean & normalize predictions to sum to 1 ---
# Set negatives to zero, then normalize each row so sums to 1. If sum==0 keep zeros.
pred_df = pred_df.clip(lower=0)
row_sums = pred_df.sum(axis=1)
zero_sum_mask = row_sums == 0
# divide to 1 (fractions)
pred_df.loc[~zero_sum_mask, :] = pred_df.loc[~zero_sum_mask, :].div(row_sums[~zero_sum_mask], axis=0)

# If due to numerical rounding the rows don't sum exactly to 1, distribute the small residual to the max mineral
residual = 1.0 - pred_df.sum(axis=1)
max_idx = pred_df.idxmax(axis=1)
for i, r in residual.items():
    if abs(r) > 1e-12:
        pred_df.at[i, max_idx[i]] += r


# --- 5. Concatenate and save predictions ---
results_df = pd.concat([new_data.reset_index(drop=True), pred_df.reset_index(drop=True)], axis=1)
results_df.to_excel(prediction_output_path, index=False, engine='openpyxl')
print(f"✓ Saved predictions: {prediction_output_path}")


# --- 6. Evaluate against calculated values if available ---
calc_cols = [m + '_Calculated' for m in mineral_names]
if not set(calc_cols).issubset(results_df.columns):
    print("Calculated mineral columns not found in results; skipping metric calculations and plots.")
else:
    metrics = []
    # Compute metrics per mineral
    for m in mineral_names:
        y_true = results_df[m + '_Calculated']
        y_pred = results_df[m + '_Predicted']

        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)

        metrics.append({'Mineral': m, 'Dataset': 'Blind Test', 'MAE': mae, 'RMSE': rmse, 'R2_Score': r2})
        print(f"{m}: MAE={mae:.4f}, RMSE={rmse:.4f}, R²={r2:.4f}")

    # Save metrics summary
    metrics_df = pd.DataFrame(metrics)
    metrics_path = os.path.join(output_dir, 'BlindTest_Metrics_Summary.xlsx')
    metrics_df.to_excel(metrics_path, index=False)
    print(f"✓ Saved metrics: {metrics_path}")

    # Create and save crossplots
    for i, m in enumerate(mineral_names):
        plt.figure(figsize=(6, 4))
        plt.scatter(results_df[m + '_Calculated'], results_df[m + '_Predicted'], alpha=0.5, s=40)
        mn = results_df[m + '_Calculated'].min()
        mx = results_df[m + '_Calculated'].max()
        plt.plot([mn, mx], [mn, mx], 'r--', linewidth=1.5)
        r2v = r2_score(results_df[m + '_Calculated'], results_df[m + '_Predicted'])
        plt.text(0.05, 0.95, f"R² = {r2v:.3f}", transform=plt.gca().transAxes, fontsize=14, verticalalignment='top')
        plt.xlabel('Calculated Values', fontsize=14)
        plt.ylabel('Predicted Values', fontsize=14)
        plt.title(f'{m} (Blind Test)', fontsize=16)
        plt.tick_params(axis='both', which='major', labelsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        plot_path = os.path.join(output_dir, f'{m}_BlindTest_Crossplot.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved: {os.path.basename(plot_path)}")

    print("\nAll blind-test results saved to:", output_dir)