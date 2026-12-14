import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import warnings

warnings.filterwarnings('ignore')

# ==========================================
# 1. LOAD AND PREPARE DATA
# ==========================================
file_name = 'karachi_port_10_year_dataset_readme.xlsx'
df = pd.read_excel(file_name, sheet_name='Monthly_Summary')

features = ['vessel_calls_est_KPT_annual_controlled', 'avg_berth_hours_baseline_from_prior_reconstruction',
            'fuel_total_t_baseline_from_prior_reconstruction', 'shore_power_connection_share_scenario',
            'cargo_ton_baseline_from_prior_reconstruction']
target = 'CO2_t_est_TtW'

df['month_num'] = pd.to_datetime(df['month']).dt.month
df['month_sin'] = np.sin(2 * np.pi * df['month_num'] / 12)
df['month_cos'] = np.cos(2 * np.pi * df['month_num'] / 12)
features.extend(['month_sin', 'month_cos'])

# ==========================================
# 2. WALK-FORWARD VALIDATION
# ==========================================
print("Starting Model Training and Walk-Forward Validation...")

results = {'Fold': [], 'CNN-LSTM RMSE': [], 'Month-of-Year Mean RMSE': [], 'Seasonal Naive RMSE': []}
all_predictions = pd.DataFrame(columns=['Date', 'Actual', 'CNN_LSTM', 'Month_Mean', 'Seasonal_Naive'])

train_size = 12
n_folds = 4
lookback = 3

for fold in range(n_folds):
    train_end = train_size + (fold * 3)
    test_end = train_end + 3

    train_df = df.iloc[:train_end]
    test_df = df.iloc[train_end:test_end]

    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    X_train_raw = scaler_X.fit_transform(train_df[features])
    y_train_raw = scaler_y.fit_transform(train_df[[target]])

    # --- Create Training Sequences ---
    X_train, y_train = [], []
    for i in range(len(X_train_raw) - lookback):
        X_train.append(X_train_raw[i:(i + lookback)])
        y_train.append(y_train_raw[i + lookback])
    X_train, y_train = np.array(X_train), np.array(y_train)

    # --- Create Test Sequences (Simplified) ---
    test_X_raw = scaler_X.transform(test_df[features])
    test_y_raw = scaler_y.transform(test_df[[target]])

    # Combine last 'lookback' months of train with test months
    combined_X = np.vstack((X_train_raw[-lookback:], test_X_raw))

    X_test = []
    for i in range(len(test_X_raw)):
        X_test.append(combined_X[i:(i + lookback)])
    X_test = np.array(X_test)

    # --- Model 1: CNN-LSTM ---
    model = Sequential([
        Conv1D(filters=16, kernel_size=2, activation='relu', padding='same', input_shape=(lookback, len(features))),
        Dropout(0.2),
        LSTM(16),
        Dropout(0.2),
        Dense(1)
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
    model.fit(X_train, y_train, epochs=50, batch_size=4, verbose=0)

    preds_dl_scaled = model.predict(X_test, verbose=0)
    preds_dl = scaler_y.inverse_transform(preds_dl_scaled).flatten()
    actuals = test_df[target].values

    # --- Model 2: Month-of-Year Mean Baseline ---
    preds_mean = []
    for m in test_df['month_num']:
        mean_val = train_df[train_df['month_num'] == m][target].mean()
        preds_mean.append(mean_val)
    preds_mean = np.array(preds_mean)

    # --- Model 3: Seasonal Naive Baseline ---
    preds_naive = []
    for idx, row in test_df.iterrows():
        past_val = df[(df['year'] == row['year'] - 1) & (df['month_num'] == row['month_num'])][target].values
        preds_naive.append(past_val[0] if len(past_val) > 0 else train_df[target].mean())
    preds_naive = np.array(preds_naive)

    # Calculate RMSE
    rmse_dl = np.sqrt(mean_squared_error(actuals, preds_dl))
    rmse_mean = np.sqrt(mean_squared_error(actuals, preds_mean))
    rmse_naive = np.sqrt(mean_squared_error(actuals, preds_naive))

    results['Fold'].append(f"Fold {fold + 1}")
    results['CNN-LSTM RMSE'].append(rmse_dl)
    results['Month-of-Year Mean RMSE'].append(rmse_mean)
    results['Seasonal Naive RMSE'].append(rmse_naive)

    fold_data = pd.DataFrame({
        'Date': test_df['month'].values,
        'Actual': actuals,
        'CNN_LSTM': preds_dl,
        'Month_Mean': preds_mean,
        'Seasonal_Naive': preds_naive
    })
    all_predictions = pd.concat([all_predictions, fold_data], ignore_index=True)

# ==========================================
# 3. SAVE RESULTS TABLE FOR PAPER
# ==========================================
results_df = pd.DataFrame(results)
mean_row = pd.DataFrame([{'Fold': 'MEAN RMSE',
                          'CNN-LSTM RMSE': results_df['CNN-LSTM RMSE'].mean(),
                          'Month-of-Year Mean RMSE': results_df['Month-of-Year Mean RMSE'].mean(),
                          'Seasonal Naive RMSE': results_df['Seasonal Naive RMSE'].mean()}])
results_df = pd.concat([results_df, mean_row], ignore_index=True)
results_df.to_csv('Final_Results_Table.csv', index=False)
print("\nResults Table Saved as 'Final_Results_Table.csv' (Open this in Excel to copy into Word)")

# ==========================================
# 4. GENERATE FIGURE 1: BAR CHART OF RMSE
# ==========================================
plt.figure(figsize=(8, 5))
sns.set_theme(style="whitegrid")
plot_data = results_df[results_df['Fold'] == 'MEAN RMSE'].melt(var_name='Model', value_name='RMSE')
plot_data = plot_data[plot_data['Model'] != 'Fold']

ax = sns.barplot(x='Model', y='RMSE', data=plot_data, palette=['#d62728', '#2ca02c', '#1f77b4'])
plt.title('Forecast Error (RMSE) on Karachi Port Modeled Data', fontsize=14, fontweight='bold')
plt.ylabel('RMSE (t CO₂)', fontsize=12)
plt.xlabel('Model', fontsize=12)
for i, v in enumerate(plot_data['RMSE']):
    ax.text(i, v + 2, f"{v:.2f}", ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig('Figure1_RMSE_Comparison.png', dpi=300)
plt.close()

# ==========================================
# 5. GENERATE FIGURE 2: TIME SERIES PLOT
# ==========================================
plt.figure(figsize=(12, 6))
plt.plot(all_predictions['Date'], all_predictions['Actual'], label='Actual Data (Modeled)', marker='o', color='black',
         linewidth=2)
plt.plot(all_predictions['Date'], all_predictions['CNN_LSTM'], label='CNN-LSTM Prediction', marker='x', linestyle='--',
         color='#d62728')
plt.plot(all_predictions['Date'], all_predictions['Month_Mean'], label='Month-of-Year Mean', marker='s', linestyle=':',
         color='#2ca02c')

plt.title('Actual vs Predicted CO₂ (2024 Walk-Forward Validation)', fontsize=14, fontweight='bold')
plt.ylabel('CO₂ (t)', fontsize=12)
plt.xlabel('Month', fontsize=12)
plt.xticks(rotation=45)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('Figure2_Time_Series.png', dpi=300)
plt.close()

print("\nFigures successfully generated and saved in your project folder:")
print("1. Figure1_RMSE_Comparison.png")
print("2. Figure2_Time_Series.png")