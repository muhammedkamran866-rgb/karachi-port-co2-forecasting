import pandas as pd
import numpy as np

# 1. Load the data
file_name = 'karachi_port_10_year_dataset_readme.xlsx'
df_monthly = pd.read_excel(file_name, sheet_name='Monthly_Summary')
df_vessel = pd.read_excel(file_name, sheet_name='Vessel_Type_Monthly')
df_fuel = pd.read_excel(file_name, sheet_name='Fuel_Grade_Detail')

print("\n=== 1. ANNUAL MEAN CHECK ===")
# The biggest red flag from the old paper was that annual means were identical.
annual_means = df_monthly.groupby('year')['CO2_t_est_TtW'].mean()
print(annual_means)

print("\n=== 2. THE FUEL-TO-CO2 RATIO CHECK ===")
# Does CO2 exactly equal Fuel * 3.114 (or some other fixed ratio)?
df_monthly['ratio'] = df_monthly['CO2_t_est_TtW'] / df_monthly['fuel_total_t_baseline_from_prior_reconstruction']
print(df_monthly['ratio'].describe())

print("\n=== 3. VESSEL SHARE CHECK ===")
# Check if 'share_of_calls_assumed' changes month-to-month for Container ships
container_shares = df_vessel[df_vessel['vessel_type'] == 'Container']['share_of_calls_assumed'].unique()
print(f"Unique Container shares across all months: {container_shares}")

print("\n=== 4. FUEL GRADE SHARE CHECK ===")
# Check if VLSFO share within Container ships is always exactly 0.82
vlsfo_shares = df_fuel[(df_fuel['vessel_type'] == 'Container') & (df_fuel['fuel_grade'] == 'VLSFO')]['assumed_grade_share_within_vessel_type'].unique()
print(f"Unique VLSFO shares for Container ships: {vlsfo_shares}")

print("\n=== 5. BERTH HOURS MULTIPLIER CHECK ===")
# Does avg_berth_hours just repeat a fixed pattern?
print(df_monthly[['month', 'avg_berth_hours_baseline_from_prior_reconstruction']].head(12).to_string())