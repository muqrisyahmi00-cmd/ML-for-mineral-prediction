import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from xgboost import XGBRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import numpy as np
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# Set output directory
output_dir = r'C:\Users\muqri\Documents\Justi\Muqri Research\Python Project\Results'
os.makedirs(output_dir, exist_ok=True)

# Load the dataset
file_path = r'C:\Users\muqri\Documents\Justi\Muqri Research\Python Project\Data\Train new Mineral Composition Result.xlsx'
df = pd.read_excel(file_path, engine='openpyxl')

# Select input features (X) and output targets (y)
X = df[['RHOB', 'NPHI', 'DTC']]
y = df[['Quartz', 'Calcite', 'Dolomite', 'Kaolinite', 'Montmorillonite', 'Illite', 'Chlorite']]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.05, random_state=42)

# Initialize XGBRegressor with initial parameters (these will be tuned by GridSearchCV)
xgb_model = XGBRegressor(objective='reg:squarederror')

# Use MultiOutputRegressor to handle multiple target variables
multi_target_model = MultiOutputRegressor(xgb_model)

# Define the parameter grid for GridSearchCV
param_grid = {
    'estimator__n_estimators': [50, 100, 150],
    'estimator__learning_rate': [0.05, 0.1, 0.15],
    'estimator__max_depth': [3, 4, 5, 6]
}

# Initialize GridSearchCV
grid_search = GridSearchCV(
    estimator=multi_target_model,
    param_grid=param_grid,
    scoring='neg_mean_squared_error',
    cv=5,
    verbose=2
)

# Train the model using GridSearchCV
grid_search.fit(X_train, y_train)

# Get the best model and its hyperparameters
best_model = grid_search.best_estimator_
best_params = grid_search.best_params_
print(f"Best Hyperparameters: {best_params}")

# Make predictions using the best model
y_pred = best_model.predict(X_test)
y_pred_train = best_model.predict(X_train)

# Evaluate the model
target_variables = y.columns

# Store metrics for summary
metrics_summary = []

# Evaluate training set
print("\n--- Training Set Evaluation ---")
for target in target_variables:
    y_true_train = y_train[target]
    y_pred_mineral_train = y_pred_train[:, target_variables.get_loc(target)]
    mae_train = mean_absolute_error(y_true_train, y_pred_mineral_train)
    rmse_train = np.sqrt(mean_squared_error(y_true_train, y_pred_mineral_train))
    r2_train = r2_score(y_true_train, y_pred_mineral_train)
    
    metrics_summary.append({
        'Mineral': target,
        'Dataset': 'Training',
        'MAE': mae_train,
        'RMSE': rmse_train,
        'R2_Score': r2_train
    })
    print(f"{target}: MAE={mae_train:.4f}, RMSE={rmse_train:.4f}, R²={r2_train:.4f}")

# Evaluate testing set
print("\n--- Testing Set Evaluation ---")
for target in target_variables:
    y_true_test = y_test[target]
    y_pred_mineral_test = y_pred[:, target_variables.get_loc(target)]
    mae_test = mean_absolute_error(y_true_test, y_pred_mineral_test)
    rmse_test = np.sqrt(mean_squared_error(y_true_test, y_pred_mineral_test))
    r2_test = r2_score(y_true_test, y_pred_mineral_test)
    
    metrics_summary.append({
        'Mineral': target,
        'Dataset': 'Testing',
        'MAE': mae_test,
        'RMSE': rmse_test,
        'R2_Score': r2_test
    })
    print(f"{target}: MAE={mae_test:.4f}, RMSE={rmse_test:.4f}, R²={r2_test:.4f}")

# Create crossplots for Training Set
print("\n--- Generating Crossplots for Training Set ---")
for i, target in enumerate(target_variables):
    plt.figure(figsize=(8, 6))
    plt.scatter(y_train.iloc[:, i], y_pred_train[:, i], alpha=0.5, s=50, label='Predicted vs Actual')
    plt.plot(
        [y_train.iloc[:, i].min(), y_train.iloc[:, i].max()],
        [y_train.iloc[:, i].min(), y_train.iloc[:, i].max()],
        'r--', linewidth=2, label='Ideal'
    )

    r2_value_train = r2_score(y_train.iloc[:, i], y_pred_train[:, i])
    plt.text(0.05, 0.95, f"R² = {r2_value_train:.3f}", transform=plt.gca().transAxes, fontsize=12, verticalalignment='top')

    plt.xlabel("Actual Values", fontsize=14)
    plt.ylabel("Predicted Values", fontsize=14)
    plt.tick_params(axis='both', which='major', labelsize=12)
    plt.title(f"{target} (Training Set)", fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
        
    plot_path = os.path.join(output_dir, f'{target}_Training_Crossplot.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: {target}_Training_Crossplot.png")

# Create crossplots for Testing Set
print("\n--- Generating Crossplots for Testing Set ---")
for i, target in enumerate(target_variables):
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test.iloc[:, i], y_pred[:, i], alpha=0.5, s=50, label='Predicted vs Actual')
    plt.plot(
        [y_test.iloc[:, i].min(), y_test.iloc[:, i].max()],
        [y_test.iloc[:, i].min(), y_test.iloc[:, i].max()],
        'r--', linewidth=2, label='Ideal'
    )

    r2_value_test = r2_score(y_test.iloc[:, i], y_pred[:, i])
    plt.text(0.05, 0.95, f"R² = {r2_value_test:.3f}", transform=plt.gca().transAxes, fontsize=12, verticalalignment='top')

    plt.xlabel("Actual Values", fontsize=14)
    plt.ylabel("Predicted Values", fontsize=14)
    plt.tick_params(axis='both', which='major', labelsize=12)
    plt.title(f"{target} (Testing Set)", fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
        
    plot_path = os.path.join(output_dir, f'{target}_Testing_Crossplot.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: {target}_Testing_Crossplot.png")

# Save prediction results
print("\n--- Saving Results ---")
results_df = X_test.reset_index(drop=True).copy()
results_df[[mineral + '_Actual' for mineral in target_variables]] = y_test.reset_index(drop=True)
results_df[[mineral + '_Predicted' for mineral in target_variables]] = y_pred

# Normalize predicted values to sum to 100
predicted_cols = [mineral + '_Predicted' for mineral in target_variables]
results_df[predicted_cols] = results_df[predicted_cols].div(
    results_df[predicted_cols].sum(axis=1).replace(0, np.nan), axis=0
) * 100

output_predictions_path = os.path.join(output_dir, 'Prediction_Results.xlsx')
results_df.to_excel(output_predictions_path, index=False)
print(f"✓ Saved: Prediction_Results.xlsx")

# Save metrics summary
metrics_df = pd.DataFrame(metrics_summary)
output_metrics_path = os.path.join(output_dir, 'Metrics_Summary.xlsx')
metrics_df.to_excel(output_metrics_path, index=False)
print(f"✓ Saved: Metrics_Summary.xlsx")

print("\n" + "="*60)
print("METRICS SUMMARY")
print("="*60)
print(metrics_df.to_string(index=False))
print("="*60)

# Save the trained model
model_path = os.path.join(output_dir, 'xgb_multioutput_model.pkl')
joblib.dump(best_model, model_path)
print(f"\n✓ Model saved: xgb_multioutput_model.pkl")

print(f"\n{'='*60}")
print(f"✓ All results saved to: {output_dir}")
print(f"{'='*60}")