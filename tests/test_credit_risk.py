"""Test suite for bank risk analytics."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

RAW = Path('/home/claude/bank-risk-analytics/data/raw')
PROCESSED = Path('/home/claude/bank-risk-analytics/data/processed')


@pytest.fixture(scope='module')
def loans():
    if not (RAW / 'loans.csv').exists():
        pytest.skip('Run src/etl/generate_data.py first')
    return pd.read_csv(RAW / 'loans.csv', parse_dates=['origination_date', 'default_date'])


@pytest.fixture(scope='module')
def transactions():
    if not (RAW / 'transactions.csv').exists():
        pytest.skip('Run src/etl/generate_data.py first')
    return pd.read_csv(RAW / 'transactions.csv', parse_dates=['transaction_datetime'])


@pytest.fixture(scope='module')
def staging():
    if not (PROCESSED / 'ifrs9_staging.csv').exists():
        pytest.skip('Run src/credit_risk/pd_model.py first')
    return pd.read_csv(PROCESSED / 'ifrs9_staging.csv')


# ============================================================
# Loan data integrity
# ============================================================

def test_loans_have_positive_principal(loans):
    assert (loans['principal_brl'] > 0).all()


def test_loan_status_values(loans):
    assert set(loans['status'].unique()).issubset({'current', 'paid_off', 'defaulted'})


def test_defaulted_loans_have_default_date(loans):
    defaulted = loans[loans['status'] == 'defaulted']
    assert defaulted['default_date'].notna().all()


def test_default_rate_is_realistic(loans):
    """Default rate should be between 5% and 30% — a realistic retail range."""
    rate = (loans['status'] == 'defaulted').mean()
    assert 0.05 <= rate <= 0.30, f'Default rate of {rate:.2%} is outside realistic range'


# ============================================================
# Transaction data integrity
# ============================================================

def test_transactions_have_positive_amounts(transactions):
    assert (transactions['amount_brl'] > 0).all()


def test_fraud_label_is_binary(transactions):
    assert set(transactions['is_fraud'].unique()).issubset({0, 1})


def test_fraud_rate_is_realistic(transactions):
    """Fraud rate should be between 0.1% and 2% — typical retail banking."""
    rate = transactions['is_fraud'].mean()
    assert 0.001 <= rate <= 0.02, f'Fraud rate of {rate:.2%} is outside realistic range'


# ============================================================
# IFRS 9 staging logic
# ============================================================

def test_all_loans_assigned_to_stage(staging):
    assert staging['stage'].isin([1, 2, 3]).all()


def test_defaulted_loans_are_stage_3(staging):
    """All loans with status='defaulted' must be Stage 3."""
    defaulted = staging[staging['status'] == 'defaulted']
    assert (defaulted['stage'] == 3).all()


def test_loans_with_dpd_90_plus_are_stage_3(staging):
    high_dpd = staging[staging['days_past_due'] >= 90]
    assert (high_dpd['stage'] == 3).all()


def test_ecl_is_non_negative(staging):
    assert (staging['ecl_brl'] >= 0).all()


def test_ecl_does_not_exceed_ead(staging):
    """ECL should never exceed the exposure (loss can't exceed what's at risk)."""
    assert (staging['ecl_brl'] <= staging['ead']).all()
