"""
Synthetic Banking Dataset Generator
====================================
Generates a realistic banking dataset for portfolio analytics:
  - customers      : retail bank customers with KYC-style attributes
  - accounts       : checking, savings, and credit accounts
  - transactions   : day-to-day banking activity (with embedded fraud)
  - loans          : credit products with full lifecycle (origination -> default)
  - credit_bureau  : external credit history snapshots

Design choices that matter for credit-risk and fraud realism
------------------------------------------------------------
* Default rates are correlated with income, debt-to-income (DTI),
  bureau score, and number of past delinquencies — not random.
* Fraud transactions are NOT random outliers; they follow known
  patterns: (1) sudden geo-location change, (2) high amount at
  unusual hour, (3) merchant category abuse, (4) transaction
  velocity spikes.
* Loan amortization is computed correctly (price formula) so
  balances and IFRS 9 stages can be reconstructed.

Scale
-----
~ 30k customers · ~ 50k accounts · ~ 1.2M transactions · ~ 18k loans
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

np.random.seed(42)

# ---------- Configuration ----------
N_CUSTOMERS = 30_000
START_DATE = datetime(2023, 1, 1)
END_DATE = datetime(2024, 12, 31)
OUTPUT_DIR = Path('/home/claude/bank-risk-analytics/data/raw')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(message)s', datefmt='%H:%M:%S')
log = logging.getLogger('gen')


# ============================================================
# 1. CUSTOMERS
# ============================================================
log.info('Generating customers...')

customers = pd.DataFrame({
    'customer_id': [f'C{str(i).zfill(7)}' for i in range(1, N_CUSTOMERS + 1)],
    'signup_date': pd.to_datetime(np.random.choice(
        pd.date_range('2018-01-01', END_DATE), N_CUSTOMERS)),
    'birth_date': pd.to_datetime(np.random.choice(
        pd.date_range('1950-01-01', '2005-12-31'), N_CUSTOMERS)),
    'state': np.random.choice(
        ['SP', 'RJ', 'MG', 'RS', 'PR', 'SC', 'BA', 'GO', 'DF', 'CE', 'PE', 'AM'],
        N_CUSTOMERS,
        p=[0.30, 0.13, 0.10, 0.07, 0.07, 0.05, 0.06, 0.05, 0.05, 0.04, 0.04, 0.04]
    ),
    'employment_status': np.random.choice(
        ['employed', 'self_employed', 'retired', 'unemployed', 'student'],
        N_CUSTOMERS, p=[0.55, 0.20, 0.12, 0.08, 0.05]
    ),
    'education': np.random.choice(
        ['high_school', 'some_college', 'bachelor', 'graduate'],
        N_CUSTOMERS, p=[0.25, 0.30, 0.30, 0.15]
    ),
})

# Income correlates with education and employment
edu_multiplier = customers['education'].map({
    'high_school': 1.0, 'some_college': 1.4, 'bachelor': 2.2, 'graduate': 3.2
})
emp_multiplier = customers['employment_status'].map({
    'employed': 1.0, 'self_employed': 1.1, 'retired': 0.6,
    'unemployed': 0.2, 'student': 0.3
})
customers['monthly_income_brl'] = np.clip(
    np.random.lognormal(7.8, 0.6, N_CUSTOMERS) * edu_multiplier * emp_multiplier,
    1_000, 80_000
).round(2)

# Bureau score (0..1000 — Brazilian standard, e.g. Serasa)
# Higher income → slightly higher score, but with substantial noise
bureau_base = 500 + (np.log1p(customers['monthly_income_brl']) - 7) * 30
customers['bureau_score'] = np.clip(
    bureau_base + np.random.normal(0, 120, N_CUSTOMERS), 0, 1000
).round().astype(int)

customers['risk_band'] = pd.cut(
    customers['bureau_score'],
    bins=[0, 300, 500, 700, 850, 1000],
    labels=['E', 'D', 'C', 'B', 'A']
)

log.info(f'  -> {len(customers):,} customers')


# ============================================================
# 2. ACCOUNTS
# ============================================================
log.info('Generating accounts...')

account_records = []
acc_counter = 1

for _, c in customers.iterrows():
    # Almost everyone has a checking account
    account_records.append({
        'account_id': f'A{str(acc_counter).zfill(8)}',
        'customer_id': c['customer_id'],
        'account_type': 'checking',
        'opened_at': c['signup_date'].date(),
        'status': 'active',
        'current_balance_brl': round(np.random.lognormal(6.5, 1.2), 2),
    })
    acc_counter += 1

    # 70% have savings
    if np.random.random() < 0.70:
        account_records.append({
            'account_id': f'A{str(acc_counter).zfill(8)}',
            'customer_id': c['customer_id'],
            'account_type': 'savings',
            'opened_at': (c['signup_date'] + timedelta(days=int(np.random.uniform(0, 365)))).date(),
            'status': 'active',
            'current_balance_brl': round(np.random.lognormal(7.5, 1.5), 2),
        })
        acc_counter += 1

    # Credit card ownership correlates with bureau score
    cc_prob = min(0.85, c['bureau_score'] / 1000)
    if np.random.random() < cc_prob:
        # Credit limit scales with income
        limit = round(c['monthly_income_brl'] * np.random.uniform(0.5, 4.0), 2)
        balance = round(limit * np.random.uniform(0, 0.85), 2)
        account_records.append({
            'account_id': f'A{str(acc_counter).zfill(8)}',
            'customer_id': c['customer_id'],
            'account_type': 'credit_card',
            'opened_at': (c['signup_date'] + timedelta(days=int(np.random.uniform(30, 730)))).date(),
            'status': 'active',
            'current_balance_brl': balance,
            'credit_limit_brl': limit,
        })
        acc_counter += 1

accounts = pd.DataFrame(account_records)
accounts['credit_limit_brl'] = accounts.get('credit_limit_brl', np.nan)
log.info(f'  -> {len(accounts):,} accounts')


# ============================================================
# 3. TRANSACTIONS (with embedded fraud patterns) — vectorized
# ============================================================
log.info('Generating transactions (vectorized)...')

MERCHANT_CATEGORIES = [
    'grocery', 'restaurant', 'fuel', 'pharmacy', 'utilities',
    'subscription', 'transport', 'electronics', 'clothing',
    'travel', 'cash_withdrawal', 'transfer'
]
CATEGORY_WEIGHTS = [0.20, 0.15, 0.10, 0.06, 0.08, 0.05, 0.10, 0.05, 0.08, 0.03, 0.05, 0.05]

CATEGORY_AVG_AMOUNT = {
    'grocery': 180, 'restaurant': 90, 'fuel': 220, 'pharmacy': 80,
    'utilities': 250, 'subscription': 50, 'transport': 30,
    'electronics': 600, 'clothing': 250, 'travel': 1500,
    'cash_withdrawal': 400, 'transfer': 800,
}

# Sample 50% of accounts to keep dataset under 1.5M tx
sampled_accounts = accounts.sample(frac=0.50, random_state=42).reset_index(drop=True)

# How many tx per account, by type
tx_per_account = np.where(
    sampled_accounts['account_type'].values == 'savings', np.random.poisson(8, len(sampled_accounts)),
    np.where(
        sampled_accounts['account_type'].values == 'credit_card', np.random.poisson(35, len(sampled_accounts)),
        np.random.poisson(60, len(sampled_accounts))
    )
)
total_tx = int(tx_per_account.sum())
log.info(f'  generating {total_tx:,} transactions in batches...')

# Repeat each account's metadata tx_per_account times
account_ids   = np.repeat(sampled_accounts['account_id'].values,   tx_per_account)
customer_ids  = np.repeat(sampled_accounts['customer_id'].values,  tx_per_account)
opened_at     = np.repeat(pd.to_datetime(sampled_accounts['opened_at']).values, tx_per_account)

# Random transaction date between opened_at and END_DATE
opened_ts = pd.to_datetime(opened_at).astype('int64') // 10**9  # seconds
end_ts = int(END_DATE.timestamp())
rand_offset = np.random.uniform(0, 1, total_tx) * (end_ts - opened_ts)
tx_ts = opened_ts + rand_offset.astype('int64')
# Force hour distribution centered on mid-day
hours = np.clip(np.random.normal(13, 4, total_tx), 0, 23).astype(int)
tx_dt = pd.to_datetime(tx_ts, unit='s').floor('h') + pd.to_timedelta(hours, unit='h') \
        + pd.to_timedelta(np.random.randint(0, 60, total_tx), unit='m')

# Filter out anything past END_DATE
mask = tx_dt <= END_DATE
account_ids  = account_ids[mask]
customer_ids = customer_ids[mask]
tx_dt        = tx_dt[mask]
n = len(tx_dt)

categories = np.random.choice(MERCHANT_CATEGORIES, n, p=CATEGORY_WEIGHTS)
avg_amounts = np.array([CATEGORY_AVG_AMOUNT[c] for c in categories])
amounts = np.maximum(5, np.random.gamma(2.0, avg_amounts / 2.0)).round(2)

channels = np.random.choice(
    ['debit_card', 'credit_card', 'pix', 'wire_transfer', 'atm'],
    n, p=[0.30, 0.30, 0.25, 0.10, 0.05]
)
countries = np.random.choice(
    ['BR', 'US', 'AR', 'PT', 'Other'], n, p=[0.93, 0.03, 0.01, 0.01, 0.02]
)

transactions = pd.DataFrame({
    'transaction_id': [f'T{str(i).zfill(10)}' for i in range(1, n + 1)],
    'account_id': account_ids,
    'customer_id': customer_ids,
    'transaction_datetime': tx_dt,
    'amount_brl': amounts,
    'merchant_category': categories,
    'channel': channels,
    'merchant_country': countries,
    'is_fraud': 0,
})

# ---------- Inject fraud patterns ----------
log.info('Injecting fraud patterns...')

n_fraud_target = int(n * 0.005)  # 0.5% fraud rate
fraud_indices = np.random.choice(n, n_fraud_target, replace=False)

# Pattern 1: high amount (5-20x normal)
high_amt = np.random.choice(fraud_indices, len(fraud_indices) // 4, replace=False)
transactions.loc[high_amt, 'amount_brl'] = (
    transactions.loc[high_amt, 'merchant_category'].map(CATEGORY_AVG_AMOUNT).values
    * np.random.uniform(5, 20, len(high_amt))
).round(2)

# Pattern 2: foreign geo
remaining = np.setdiff1d(fraud_indices, high_amt)
foreign_geo = np.random.choice(remaining, len(remaining) // 3, replace=False)
transactions.loc[foreign_geo, 'merchant_country'] = np.random.choice(
    ['RU', 'CN', 'NG', 'UA', 'IN'], len(foreign_geo)
)
transactions.loc[foreign_geo, 'amount_brl'] = (
    transactions.loc[foreign_geo, 'amount_brl'] * np.random.uniform(2, 8, len(foreign_geo))
).round(2)

# Pattern 3: unusual hour (overnight)
remaining = np.setdiff1d(remaining, foreign_geo)
unusual_hour = np.random.choice(remaining, len(remaining) // 2, replace=False)
new_hours = np.random.choice([2, 3, 4, 5], len(unusual_hour))
transactions.loc[unusual_hour, 'transaction_datetime'] = pd.to_datetime(
    transactions.loc[unusual_hour, 'transaction_datetime']
).dt.floor('D') + pd.to_timedelta(new_hours, unit='h')
transactions.loc[unusual_hour, 'amount_brl'] = (
    transactions.loc[unusual_hour, 'amount_brl'] * np.random.uniform(2, 5, len(unusual_hour))
).round(2)

# Mark all as fraud
transactions.loc[fraud_indices, 'is_fraud'] = 1

# Pattern 4: velocity — clone some fraud rows in next 5 min
velocity = np.random.choice(np.setdiff1d(remaining, unusual_hour),
                              max(1, len(remaining) // 4), replace=False)
clones = []
for idx in velocity:
    base = transactions.loc[idx].copy()
    for _ in range(np.random.randint(3, 8)):
        cl = base.copy()
        cl['transaction_id'] = f'T{str(n + len(clones) + 1).zfill(10)}'
        cl['transaction_datetime'] = base['transaction_datetime'] + pd.Timedelta(
            minutes=int(np.random.uniform(1, 5))
        )
        cl['amount_brl'] = round(np.random.uniform(50, 500), 2)
        cl['is_fraud'] = 1
        clones.append(cl)

if clones:
    transactions = pd.concat([transactions, pd.DataFrame(clones)], ignore_index=True)

transactions = transactions.sort_values('transaction_datetime').reset_index(drop=True)
log.info(f'  -> {len(transactions):,} transactions ({transactions["is_fraud"].sum():,} fraud, '
         f'{transactions["is_fraud"].mean() * 100:.2f}%)')


# ============================================================
# 4. LOANS (with realistic default behavior)
# ============================================================
log.info('Generating loans...')

# 30% of customers have at least one loan
loan_customers = customers.sample(frac=0.30, random_state=42)

loan_records = []
loan_counter = 1

LOAN_PRODUCTS = {
    'personal':       {'rate': 0.045, 'term_min': 6,  'term_max': 60,  'amt_min': 1000,  'amt_max': 50000},
    'auto':           {'rate': 0.018, 'term_min': 24, 'term_max': 60,  'amt_min': 15000, 'amt_max': 150000},
    'mortgage':       {'rate': 0.009, 'term_min': 60, 'term_max': 360, 'amt_min': 80000, 'amt_max': 800000},
    'credit_line':    {'rate': 0.080, 'term_min': 6,  'term_max': 24,  'amt_min': 500,   'amt_max': 20000},
}

for _, c in loan_customers.iterrows():
    n_loans = np.random.choice([1, 2, 3], p=[0.70, 0.25, 0.05])

    for _ in range(n_loans):
        product = np.random.choice(list(LOAN_PRODUCTS.keys()), p=[0.45, 0.20, 0.15, 0.20])
        cfg = LOAN_PRODUCTS[product]

        principal = round(np.random.uniform(cfg['amt_min'], cfg['amt_max']), 2)
        term_months = int(np.random.uniform(cfg['term_min'], cfg['term_max']))
        rate = cfg['rate']

        origination_date = c['signup_date'] + timedelta(
            days=int(np.random.uniform(60, 1500))
        )
        if origination_date > END_DATE:
            continue

        # Default probability driven by bureau score, DTI proxy, and a noise term
        dti_proxy = principal / (c['monthly_income_brl'] * term_months)  # crude DTI
        score_norm = c['bureau_score'] / 1000

        pd_score = np.clip(
            0.25
            - 0.30 * score_norm
            + 0.40 * np.tanh(dti_proxy * 2)
            + np.random.normal(0, 0.05),
            0.005, 0.85
        )

        defaulted = np.random.random() < pd_score
        if defaulted:
            # Default occurs between 90 and 80% of term elapsed
            default_progress = np.random.uniform(0.15, 0.80)
            default_date = origination_date + timedelta(days=int(term_months * 30 * default_progress))
            status = 'defaulted' if default_date <= END_DATE else 'current'
            if status != 'defaulted':
                default_date = None
        else:
            default_date = None
            # Status depends on how much of the term has passed
            elapsed_months = (END_DATE - origination_date).days / 30
            if elapsed_months >= term_months:
                status = 'paid_off'
            else:
                status = 'current'

        # Days past due (DPD): drives IFRS 9 staging
        if status == 'defaulted':
            dpd = np.random.choice([90, 120, 180, 270, 365], p=[0.30, 0.25, 0.20, 0.15, 0.10])
        elif status == 'current':
            # Most current loans have DPD = 0; some have small delays
            dpd = int(np.random.choice([0, 0, 0, 0, 15, 30, 60], p=[0.55, 0.10, 0.10, 0.05, 0.10, 0.06, 0.04]))
        else:
            dpd = 0

        loan_records.append({
            'loan_id': f'L{str(loan_counter).zfill(7)}',
            'customer_id': c['customer_id'],
            'product_type': product,
            'origination_date': origination_date.date(),
            'principal_brl': principal,
            'interest_rate_monthly': rate,
            'term_months': term_months,
            'monthly_payment_brl': round(
                principal * (rate * (1 + rate)**term_months)
                          / ((1 + rate)**term_months - 1), 2),
            'status': status,
            'default_date': default_date.date() if default_date else None,
            'days_past_due': dpd,
            'pd_at_origination': round(pd_score, 4),
        })
        loan_counter += 1

loans = pd.DataFrame(loan_records)
log.info(f'  -> {len(loans):,} loans ({(loans["status"] == "defaulted").sum():,} defaulted, '
         f'{(loans["status"] == "defaulted").mean() * 100:.2f}%)')


# ============================================================
# 5. CREDIT BUREAU snapshots (quarterly)
# ============================================================
log.info('Generating credit bureau snapshots...')

bureau_records = []
b_counter = 1

# Quarterly snapshots for the analysis period
snapshot_dates = pd.date_range(START_DATE, END_DATE, freq='QS')

for snapshot in snapshot_dates:
    sample = customers.sample(frac=0.6, random_state=int(snapshot.timestamp()) % 100_000)
    for _, c in sample.iterrows():
        # Score drifts slightly over time
        score_drift = np.random.normal(0, 30)
        new_score = int(np.clip(c['bureau_score'] + score_drift, 0, 1000))
        bureau_records.append({
            'bureau_record_id': f'B{str(b_counter).zfill(8)}',
            'customer_id': c['customer_id'],
            'snapshot_date': snapshot.date(),
            'bureau_score': new_score,
            'open_accounts': int(np.random.poisson(4)),
            'past_delinquencies_24m': int(np.random.poisson(0.5)) if new_score > 600
                                       else int(np.random.poisson(2.5)),
            'total_debt_brl': round(np.random.lognormal(8.5, 1.4), 2),
            'inquiries_6m': int(np.random.poisson(1.2)),
        })
        b_counter += 1

bureau = pd.DataFrame(bureau_records)
log.info(f'  -> {len(bureau):,} bureau snapshots')


# ============================================================
# Save everything
# ============================================================
log.info('\nSaving CSVs...')
customers.to_csv(OUTPUT_DIR / 'customers.csv', index=False)
accounts.to_csv(OUTPUT_DIR / 'accounts.csv', index=False)
transactions.to_csv(OUTPUT_DIR / 'transactions.csv', index=False)
loans.to_csv(OUTPUT_DIR / 'loans.csv', index=False)
bureau.to_csv(OUTPUT_DIR / 'credit_bureau.csv', index=False)

log.info('\n--- Summary ---')
log.info(f'Customers:       {len(customers):>9,}')
log.info(f'Accounts:        {len(accounts):>9,}')
log.info(f'Transactions:    {len(transactions):>9,}  ({transactions["is_fraud"].sum():,} fraud)')
log.info(f'Loans:           {len(loans):>9,}  ({(loans["status"] == "defaulted").sum():,} defaulted)')
log.info(f'Bureau records:  {len(bureau):>9,}')

total_credit_exposure = loans[loans['status'] != 'paid_off']['principal_brl'].sum()
log.info(f'\nTotal active credit exposure:  R$ {total_credit_exposure:>14,.2f}')
default_rate_value = (loans[loans['status'] == 'defaulted']['principal_brl'].sum()
                      / loans['principal_brl'].sum() * 100)
log.info(f'Portfolio default rate (value): {default_rate_value:>14.2f}%')
