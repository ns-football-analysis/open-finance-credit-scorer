import pandas as pd
import numpy as np

print("📊 Aggregating ledger data and engineering risk features...")

# 1. Load the raw data
df_profiles = pd.read_csv('user_profiles.csv')
df_ledger = pd.read_csv('transaction_ledger.csv')

# Convert date column to datetime
df_ledger['date'] = pd.to_datetime(df_ledger['date'])

# 2. Extract Basic Aggregate Metrics per User
# Calculate total inflows and outflows by category
pivot_ledger = df_ledger.pivot_table(
    index='user_id', 
    columns='category', 
    values='amount', 
    aggfunc='sum'
).fillna(0)

# Rename columns for clarity (making values positive for easier ratio math)
pivot_ledger['Total_Income'] = pivot_ledger['Income']
pivot_ledger['Total_Rent_Mortgage'] = abs(pivot_ledger['Rent_Mortgage'])
pivot_ledger['Total_Groceries'] = abs(pivot_ledger['Groceries'])
pivot_ledger['Total_Discretionary'] = abs(pivot_ledger['Discretionary'])
pivot_ledger['Total_Subscriptions'] = abs(pivot_ledger['Subscriptions'])
pivot_ledger['Total_Gambling'] = abs(pivot_ledger['Gambling'])

# Keep only the cleaned absolute columns
features = pivot_ledger[[
    'Total_Income', 'Total_Rent_Mortgage', 'Total_Groceries', 
    'Total_Discretionary', 'Total_Subscriptions', 'Total_Gambling'
]].copy()

# 3. Advanced Behavioral Feature Engineering
# Count how many times a user gambled
gambling_counts = df_ledger[df_ledger['category'] == 'Gambling'].groupby('user_id').size()
features['Gambling_Count'] = gambling_counts.reindex(features.index, fill_value=0)

# Calculate monthly income volatility (Standard Deviation of monthly salary payments)
# Filter for income rows, extract month-year, and calculate std dev per user
df_income = df_ledger[df_ledger['category'] == 'Income'].copy()
df_income['month_year'] = df_income['date'].dt.to_period('M')
monthly_income = df_income.groupby(['user_id', 'month_year'])['amount'].sum().reset_index()

income_volatility = monthly_income.groupby('user_id')['amount'].std() / monthly_income.groupby('user_id')['amount'].mean()
features['Income_Volatility'] = income_volatility.reindex(features.index, fill_value=0)

# Calculate liquidity buffers (Average running balance across the year)
avg_balance = df_ledger.groupby('user_id')['running_balance'].mean()
min_balance = df_ledger.groupby('user_id')['running_balance'].min()
features['Average_Running_Balance'] = avg_balance
features['Minimum_Balance_Reached'] = min_balance

# Ratios
features['Rent_to_Income_Ratio'] = features['Total_Rent_Mortgage'] / features['Total_Income']
features['Discretionary_to_Income_Ratio'] = features['Total_Discretionary'] / features['Total_Income']
features['Gambling_to_Income_Ratio'] = features['Total_Gambling'] / features['Total_Income']

# 4. Define our Target Variable (Ground Truth: Default Risk)
# A Grade A project needs a clear target variable. 
# We'll define a 'Default' (1) as any user whose balance dropped below -£200 during the year.
features['Defaulted'] = np.where(features['Minimum_Balance_Reached'] < -200, 1, 0)

# 5. Merge back with baseline user profile data (Age, Employment, Housing Status)
master_dataset = df_profiles.merge(features, on='user_id')

# Save the master feature set
master_dataset.to_csv('master_features.csv', index=False)

print(f"✅ Feature Engineering Complete! Master dataset created with shape: {master_dataset.shape}")
print(f"🚨 Total defaults flagged in dataset: {master_dataset['Defaulted'].sum()} out of {master_dataset.shape[0]} customers.")