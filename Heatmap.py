import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

# Set output directory
output_dir = r'C:\Users\muqri\Documents\Justi\Muqri Research\Python Project\Results'
os.makedirs(output_dir, exist_ok=True)

file_path = r'C:\Users\muqri\Documents\Justi\Muqri Research\Python Project\Results\Prediction_Results.xlsx'
df = pd.read_excel(file_path)
well_data = df[['RHOB', 'NPHI', 'DTC', 'Quartz_Predicted', 'Calcite_Predicted', 'Dolomite_Predicted', 'Kaolinite_Predicted', 'Montmorillonite_Predicted','Illite_Predicted', 'Chlorite_Predicted']]

corr = well_data.corr()

# Create figure with proper sizing
plt.figure(figsize=(10, 8))
sns.heatmap(corr, cmap='coolwarm', vmin=-1, vmax=1)
plt.title('Correlation Heatmap - Mineral Composition Data', fontsize=14, fontweight='bold')
plt.tight_layout()

# Save the heatmap
output_path = os.path.join(output_dir, 'Correlation_Heatmap_Testing.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"✓ Heatmap saved to: {output_path}")

plt.show()