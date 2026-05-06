"""
Customer Analytics — Banking Edition
=====================================
Customer-level analytics tailored to retail banking:

  * Segmentation by product holding (cross-sell opportunity matrix)
  * Customer Lifetime Value (CLV) approximation using net-revenue
    contribution from interest, fees, and float
  * Churn proxy: dormant customers (no transactions in last 90 days)
  * Risk band evolution (bureau score migration)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path('/home/claude/bank-risk-analytics/data/raw')


def load_data():
    return {
        'customers':    pd.read_csv(RAW_DIR / 'customers.csv', parse_dates=['signup_date', 'birth_date']),
        'accounts':     pd.read_csv(RAW_DIR / 'accounts.csv', parse_dates=['opened_at']),
        'transactions': pd.read_csv(RAW_DIR / 'transactions.csv', parse_dates=['transaction_datetime']),
        'loans':        pd.read_csv(RAW_DIR / 'loans.csv', parse_dates=['origination_date']),
        'bureau':       pd.read_csv(RAW_DIR / 'credit_bureau.csv', parse_dates=['snapshot_date']),
    }


def product_holding_matrix(data: dict) -> pd.DataFrame:
    """
    For each customer, count the products they hold.
    Output drives the cross-sell opportunity heatmap.
    """
    holding = data['accounts'].pivot_table(
        index='customer_id', columns='account_type',
        values='account_id', aggfunc='count', fill_value=0
    )
    holding.columns = [f'has_{c}' for c in holding.columns]
    holding = (holding > 0).astype(int)

    has_loan = data['loans'].groupby('customer_id').size().rename('has_loan').to_frame()
    has_loan['has_loan'] = (has_loan['has_loan'] > 0).astype(int)

    holding = holding.merge(has_loan, left_index=True, right_index=True, how='left').fillna(0)
    holding['product_count'] = holding.sum(axis=1)
    return holding.astype(int)


def cross_sell_opportunity(data: dict) -> pd.DataFrame:
    """
    Identify customers with the highest cross-sell expected value:
    high income, high bureau score, low product count.
    """
    customers = data['customers'][['customer_id', 'monthly_income_brl', 'bureau_score', 'risk_band']]
    holding = product_holding_matrix(data).reset_index()

    df = customers.merge(holding, on='customer_id')
    df['cross_sell_score'] = (
        (df['monthly_income_brl'] / df['monthly_income_brl'].max()) * 40
        + (df['bureau_score'] / 1000) * 40
        + (4 - df['product_count'].clip(upper=4)) / 4 * 20
    ).round(2)

    return df.sort_values('cross_sell_score', ascending=False)


def dormant_customers(data: dict, days: int = 90) -> pd.DataFrame:
    """Customers with no transactions in the last `days` days."""
    tx = data['transactions']
    cutoff = tx['transaction_datetime'].max() - pd.Timedelta(days=days)

    last_tx = tx.groupby('customer_id')['transaction_datetime'].max().reset_index()
    last_tx['is_dormant'] = (last_tx['transaction_datetime'] < cutoff).astype(int)

    customers = data['customers'][['customer_id', 'monthly_income_brl', 'bureau_score']]
    df = customers.merge(last_tx, on='customer_id', how='left')
    df['is_dormant'] = df['is_dormant'].fillna(1).astype(int)  # never transacted = dormant

    return df


def revenue_per_customer(data: dict) -> pd.DataFrame:
    """
    Approximate net revenue per customer from:
      - Loan interest income (principal × monthly rate × months active)
      - Credit-card balances at standard interchange + interest assumption
      - Wire transfer fees (R$5 per wire transaction)
    """
    loans = data['loans']
    today = pd.Timestamp.today().normalize()
    loans['months_active'] = (
        (loans['origination_date'].apply(
            lambda d: min(today, d + pd.Timedelta(days=loans['term_months'].max() * 30))
        ) - loans['origination_date']).dt.days / 30
    ).clip(lower=0).round(1)
    loans['interest_revenue'] = (
        loans['principal_brl'] * loans['interest_rate_monthly'] * loans['months_active'] * 0.5
        # 0.5 factor approximates declining balance
    ).round(2)
    loan_rev = loans.groupby('customer_id')['interest_revenue'].sum().rename('loan_revenue')

    accounts = data['accounts']
    cc = accounts[accounts['account_type'] == 'credit_card']
    cc_rev = (cc['current_balance_brl'] * 0.05 * 6).round(2)  # 5% monthly, half year average
    cc['cc_revenue'] = cc_rev
    cc_rev_by_cust = cc.groupby('customer_id')['cc_revenue'].sum()

    wires = data['transactions']
    wires = wires[wires['channel'] == 'wire_transfer']
    wire_rev = (wires.groupby('customer_id').size() * 5).rename('wire_revenue')

    df = data['customers'][['customer_id', 'monthly_income_brl', 'bureau_score']].copy()
    df = df.merge(loan_rev, on='customer_id', how='left')
    df = df.merge(cc_rev_by_cust, on='customer_id', how='left')
    df = df.merge(wire_rev, on='customer_id', how='left')
    df = df.fillna(0)
    df['total_revenue_brl'] = (df['loan_revenue'] + df['cc_revenue'] + df['wire_revenue']).round(2)

    return df.sort_values('total_revenue_brl', ascending=False)


if __name__ == '__main__':
    data = load_data()

    print('\n--- Product holding matrix (sample) ---')
    print(product_holding_matrix(data).head(10).to_string())

    print('\n--- Top 10 cross-sell opportunities ---')
    print(cross_sell_opportunity(data).head(10)[['customer_id', 'monthly_income_brl',
                                                  'bureau_score', 'product_count',
                                                  'cross_sell_score']].to_string(index=False))

    print('\n--- Dormancy summary ---')
    dormant = dormant_customers(data)
    print(f'  Total customers:    {len(dormant):,}')
    print(f'  Dormant (90+ days): {dormant["is_dormant"].sum():,} '
          f'({dormant["is_dormant"].mean() * 100:.1f}%)')

    print('\n--- Revenue concentration ---')
    rev = revenue_per_customer(data)
    total = rev['total_revenue_brl'].sum()
    top20 = rev.head(int(len(rev) * 0.20))['total_revenue_brl'].sum()
    print(f'  Total revenue:           R$ {total:>14,.2f}')
    print(f'  Top 20% of customers:    {top20 / total * 100:.1f}% of total revenue')
