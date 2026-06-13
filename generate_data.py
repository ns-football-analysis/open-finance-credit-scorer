import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

# Configuration
NUM_USERS = 100
START_DATE = datetime(2025, 6, 1)
END_DATE = datetime(2026, 6, 1)
DAYS_SPAN = (END_DATE - START_DATE).days

user_profiles = []
transactions = []
transaction_id_counter = 100000

print("🚀 Generating user profiles and transactional ledger...")

for user_id in range(1, NUM_USERS + 1):
    # 1. Assign Risk Archetype (70% Stable, 30% High-Risk/Gig Worker)
    archetype = np.random.choice(['Stable', 'High-Risk'], p=[0.7, 0.3])
    
    if archetype == 'Stable':
        age = random.randint(25, 55)
        annual_income = random.randint(35000, 75000)
        housing_status = np.random.choice(['Mortgage', 'Rent', 'Own'], p=[0.5, 0.4, 0.1])
        employment_status = 'Full-Time'
        base_discretionary_prob = 0.15
        gambling_prob = 0.01
    else:
        # High-Risk / Gig worker profiles (More volatile income, lifestyle spend)
        age = random.randint(19, 30)
        annual_income = random.randint(18000, 28000)
        housing_status = np.random.choice(['Rent', 'Live with Parents'], p=[0.8, 0.2])
        employment_status = 'Gig-Worker'
        base_discretionary_prob = 0.30
        gambling_prob = 0.08  # Higher frequency of gambling transactions

    user_profiles.append({
        'user_id': user_id,
        'age': age,
        'annual_income': annual_income,
        'employment_status': employment_status,
        'housing_status': housing_status,
        'archetype': archetype
    })

    # 2. Simulate 12 Months of Transactions
    monthly_net_salary = round((annual_income * 0.75) / 12, 2)  # Rough post-tax estimate
    monthly_rent = round(monthly_net_salary * random.uniform(0.3, 0.45), 2)
    
    current_balance = random.randint(1000, 5000)  # Initial starting balance
    
    current_date = START_DATE
    while current_date <= END_DATE:
        day_of_month = current_date.day
        
        # Monthly Income (Salary)
        if day_of_month == 28:
            if employment_status == 'Full-Time':
                salary_amt = monthly_net_salary
            else:
                # Gig workers have volatile pay dates and amounts
                salary_amt = round(monthly_net_salary * random.uniform(0.7, 1.3), 2)
                
            current_balance += salary_amt
            transactions.append([transaction_id_counter, user_id, current_date.strftime('%Y-%m-%d'), 'Income', salary_amt, current_balance])
            transaction_id_counter += 1
            
        # Monthly Fixed Outgoings (Rent/Mortgage)
        if day_of_month == 1 and housing_status in ['Rent', 'Mortgage']:
            current_balance -= monthly_rent
            transactions.append([transaction_id_counter, user_id, current_date.strftime('%Y-%m-%d'), 'Rent_Mortgage', -monthly_rent, current_balance])
            transaction_id_counter += 1

        # Monthly Fixed Outgoings (Utilities & Subscriptions)
        if day_of_month == 5:
            util_amt = random.randint(120, 250)
            current_balance -= util_amt
            transactions.append([transaction_id_counter, user_id, current_date.strftime('%Y-%m-%d'), 'Utilities', -util_amt, current_balance])
            transaction_id_counter += 1
            
            sub_count = random.randint(2, 5) if archetype == 'Stable' else random.randint(5, 10)
            sub_amt = sub_count * 12.99
            current_balance -= sub_amt
            transactions.append([transaction_id_counter, user_id, current_date.strftime('%Y-%m-%d'), 'Subscriptions', -round(sub_amt, 2), current_balance])
            transaction_id_counter += 1

        # Dynamic/Daily Outgoings (Groceries - 2-3 times a week)
        if random.random() < 0.35:
            groc_amt = random.randint(20, 90)
            current_balance -= groc_amt
            transactions.append([transaction_id_counter, user_id, current_date.strftime('%Y-%m-%d'), 'Groceries', -groc_amt, current_balance])
            transaction_id_counter += 1

        # Discretionary Spending (Shopping, Bars, Entertainment)
        if random.random() < base_discretionary_prob:
            disc_amt = random.randint(15, 150)
            current_balance -= disc_amt
            transactions.append([transaction_id_counter, user_id, current_date.strftime('%Y-%m-%d'), 'Discretionary', -disc_amt, current_balance])
            transaction_id_counter += 1

        # Gambling Transactions (Injecting risk behavior)
        if random.random() < gambling_prob:
            gamb_amt = random.randint(10, 200)
            current_balance -= gamb_amt
            transactions.append([transaction_id_counter, user_id, current_date.strftime('%Y-%m-%d'), 'Gambling', -gamb_amt, current_balance])
            transaction_id_counter += 1

        current_date += timedelta(days=1)

# Convert to DataFrames
df_profiles = pd.DataFrame(user_profiles)
df_transactions = pd.DataFrame(transactions, columns=['transaction_id', 'user_id', 'date', 'category', 'amount', 'running_balance'])

# Save to CSV
df_profiles.to_csv('user_profiles.csv', index=False)
df_transactions.to_csv('transaction_ledger.csv', index=False)

print(f"Successfully generated user_profiles.csv ({df_profiles.shape[0]} rows) and transaction_ledger.csv ({df_transactions.shape[0]} rows)!")