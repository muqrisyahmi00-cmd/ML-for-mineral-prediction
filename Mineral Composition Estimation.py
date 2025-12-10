import pandas as pd
import numpy as np
from scipy.optimize import minimize

def calculate_properties(x, nphi):
       """Calculate RHOB, NPHI, and DTC from mineral fractions"""
       mineral_densities = [2.65, 2.71, 2.85, 2.41, 2.12, 2.52, 2.76]
       rhob_coeffs = [2.65, 2.71, 2.85, 2.41, 2.12, 2.52, 2.76]
       nphi_coeffs = [-0.02, -0.01, 0.01, 0.37, 0.6, 0.3, 0.52]
       dtc_coeffs = [56, 49, 44, 80, 120, 90, 80]
       
       calculated_rhob = (1 - nphi) * sum(c * xi for c, xi in zip(rhob_coeffs, x)) + 1 * nphi
       calculated_nphi = (1 - nphi) * sum(c * xi for c, xi in zip(nphi_coeffs, x)) + 1 * nphi
       calculated_dtc = (1 - nphi) * sum(c * xi for c, xi in zip(dtc_coeffs, x)) + 189 * nphi
       
       return calculated_rhob, calculated_nphi, calculated_dtc

def objective_function(x, rhob, nphi, dtc):
       calculated_rhob, calculated_nphi, calculated_dtc = calculate_properties(x, nphi)
       return (rhob - calculated_rhob)**2 + (nphi - calculated_nphi)**2 + (dtc - calculated_dtc)**2

def mineral_solver(rhob, nphi, dtc):
       x0 = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
       constraints = (
           {'type': 'eq', 'fun': lambda x: x[0] + x[1] + x[2] + x[3] + x[4] + x[5] + x[6] - 1},
           {'type': 'ineq', 'fun': lambda x: x}
       )
       result = minimize(objective_function, x0, args=(rhob, nphi, dtc), method='SLSQP', constraints=constraints, bounds=[(0, 1)] * 7)
       return result.x

# --- Main execution ---
file_path = r'C:\Users\muqri\Documents\Justi\Muqri Research\Python Project\Data\Asgard Well.xlsx'
df = pd.read_excel(file_path)

for index, row in df.iterrows():
       rhob_value = row['RHOB']
       nphi_value = row['NPHI']
       dtc_value = row['DTC']

       mineral_fractions = mineral_solver(rhob_value, nphi_value, dtc_value)

       df.loc[index, ['Quartz_Calculated', 'Calcite_Calculated', 'Dolomite_Calculated', 'Kaolinite_Calculated', 'Montmorillonite_Calculated', 'Illite_Calculated', 'Chlorite_Calculated']] = mineral_fractions[:7]

       # Calculate properties and errors
       calculated_rhob, calculated_nphi, calculated_dtc = calculate_properties(mineral_fractions, nphi_value)

       df.loc[index, 'RHOB Error (%)'] = abs((calculated_rhob - df.loc[index, 'RHOB']) / (df.loc[index, 'RHOB'] if df.loc[index, 'RHOB'] != 0 else 1) * 100)
       df.loc[index, 'NPHI Error (%)'] = abs((calculated_nphi - df.loc[index, 'NPHI']) / (df.loc[index, 'NPHI'] if df.loc[index, 'NPHI'] != 0 else 1) * 100)
       df.loc[index, 'DTC Error (%)'] = abs((calculated_dtc - df.loc[index, 'DTC']) / (df.loc[index, 'DTC'] if df.loc[index, 'DTC'] != 0 else 1) * 100)


output_dir = r'C:\Users\muqri\Documents\Justi\Muqri Research\Python Project\Results\Asgard Well Mineral Composition Result.xlsx'
df.to_excel(output_dir, index=False)
print(f"Results saved to: {output_dir}")