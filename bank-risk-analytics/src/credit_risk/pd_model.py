"""
Credit Risk Module — Probability of Default (PD) + IFRS 9 Staging
=================================================================
Implements two production-style credit-risk artifacts:

1. PD model (Probability of Default)
   Logistic regression that scores each loan with a probability of
   default in the next 12 months. Logistic was chosen on purpose: it
   is interpretable, additive in log-odds, and is the regulator-friendly
   default in retail credit risk (Basel IRB / banking supervision tend
   to scrutinize black-box models).

2. IFRS 9 ECL staging
   Assigns each loan to Stage 1 / Stage 2 / Stage 3 per the IFRS 9
   accounting standard, then computes Expected Credit Loss (ECL):

         ECL  =  PD  ×  LGD  ×  EAD

   PD  = Probability of Default (12 months for Stage 1, lifetime for 2/3)
   LGD = Loss Given Default (1 - recovery rate)
   EAD = Exposure At Default (current outstanding principal)

Glossary (for non-banking readers)
----------------------------------
- DPD : Days Past Due — the number of days a payment is overdue.
- Stage 1 : Performing loans, no significant credit deterioration.
            Provision = 12-month ECL.
- Stage 2 : Significant increase in credit risk (typically DPD > 30
            or sharp PD increase). Provision = lifetime ECL.
- Stage 3 : Credit-impaired (defaulted, DPD > 90). Provision = lifetime
            ECL on the full exposure.
- Basel III / IFRS 9 : The two regulatory frameworks that drive credit-
            risk capital and provisioning across most major banks.
"""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, classification_report,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path('/home/claude/bank-risk-analytics/data')
RAW_DIR = DATA_DIR / 'raw'
PROCESSED_DIR = DATA_DIR / 'processed'
PROCESSED_DIR.mkdir(exist_ok=True)

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(message)s', datefmt='%H:%M:%S')
log = logging.getLogger('credit_risk')


# ============================================================
# 1. Feature engineering for PD model
# ============================================================

def build_pd_feature_table() -> pd.DataFrame:
    """
    Build a (loan, label, features) table for default prediction.

    Label
    -----
    1 if loan defaulted (status == 'defaulted'), else 0.

    Features
    --------
    - Loan attributes : principal, term, rate, monthly payment
    - Customer attributes : income, age, employment, education
    - Bureau attributes : score at the time of latest snapshot
    - Engineered : debt-to-income (DTI), payment-to-income (PTI),
      loan-to-income ratio
    """
    log.info('Loading loans, customers, and bureau...')
    loans = pd.read_csv(RAW_DIR / 'loans.csv', parse_dates=['origination_date'])
    customers = pd.read_csv(RAW_DIR / 'customers.csv', parse_dates=['signup_date', 'birth_date'])
    bureau = pd.read_csv(RAW_DIR / 'credit_bureau.csv', parse_dates=['snapshot_date'])

    # For each loan, find the bureau snapshot closest to (but before) origination
    bureau = bureau.sort_values('snapshot_date')
    loans = loans.sort_values('origination_date')

    bureau_at_orig = pd.merge_asof(
        loans[['loan_id', 'customer_id', 'origination_date']],
        bureau[['customer_id', 'snapshot_date', 'bureau_score',
                'past_delinquencies_24m', 'open_accounts',
                'total_debt_brl', 'inquiries_6m']],
        left_on='origination_date',
        right_on='snapshot_date',
        by='customer_id',
        direction='backward'
    ).drop(columns=['snapshot_date'])

    df = loans.merge(customers, on='customer_id', suffixes=('', '_cust'))
    # Drop overlapping bureau columns from customers table to avoid collision
    df = df.drop(columns=['bureau_score', 'risk_band'], errors='ignore')
    df = df.merge(bureau_at_orig.drop(columns=['origination_date']),
                   on=['loan_id', 'customer_id'], how='left')

    # Engineered features
    df['age_at_origination'] = ((df['origination_date'] - df['birth_date']).dt.days / 365.25).round(1)
    df['dti'] = df['total_debt_brl'] / (df['monthly_income_brl'] * 12)
    df['pti'] = df['monthly_payment_brl'] / df['monthly_income_brl']
    df['lti'] = df['principal_brl'] / (df['monthly_income_brl'] * 12)

    # Label
    df['default'] = (df['status'] == 'defaulted').astype(int)

    # Fill bureau NAs with portfolio medians (cold-start customers)
    for col in ['bureau_score', 'past_delinquencies_24m', 'open_accounts',
                'total_debt_brl', 'inquiries_6m']:
        df[col] = df[col].fillna(df[col].median())

    feature_cols = [
        'principal_brl', 'term_months', 'interest_rate_monthly', 'monthly_payment_brl',
        'monthly_income_brl', 'age_at_origination',
        'bureau_score', 'past_delinquencies_24m', 'open_accounts',
        'total_debt_brl', 'inquiries_6m',
        'dti', 'pti', 'lti',
    ]
    cat_cols = ['product_type', 'employment_status', 'education', 'state']

    feat_df = df[['loan_id', 'default'] + feature_cols + cat_cols].copy()
    feat_df = pd.get_dummies(feat_df, columns=cat_cols, drop_first=True)

    # Final NaN safety net — fill any remaining numeric NaN with column median
    numeric_cols = feat_df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if feat_df[col].isna().any():
            feat_df[col] = feat_df[col].fillna(feat_df[col].median())

    log.info(f'  -> feature table: {feat_df.shape[0]:,} rows × {feat_df.shape[1]} columns')
    log.info(f'  -> default rate: {feat_df["default"].mean():.2%}')
    return feat_df


# ============================================================
# 2. PD model training
# ============================================================

def train_pd_model(df: pd.DataFrame) -> dict:
    """Train interpretable logistic regression for PD."""
    feature_cols = [c for c in df.columns if c not in ['loan_id', 'default']]
    X = df[feature_cols].astype(float)
    y = df['default']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    log.info('Fitting Logistic Regression (L2 regularization)...')
    model = LogisticRegression(
        max_iter=2000, C=1.0, class_weight='balanced', random_state=42
    )
    model.fit(X_train_sc, y_train)

    y_pred = model.predict(X_test_sc)
    y_proba = model.predict_proba(X_test_sc)[:, 1]

    roc = roc_auc_score(y_test, y_proba)
    pr = average_precision_score(y_test, y_proba)
    log.info(f'ROC-AUC : {roc:.4f}')
    log.info(f'PR-AUC  : {pr:.4f}')
    log.info('Classification report:')
    print(classification_report(y_test, y_pred, target_names=['Performing', 'Default']))

    # Interpret coefficients (top 10 by absolute value)
    coef_df = pd.DataFrame({
        'feature': feature_cols,
        'coefficient': model.coef_[0],
    }).sort_values('coefficient', key=abs, ascending=False)

    log.info('Top 10 features by |coefficient|:')
    for _, r in coef_df.head(10).iterrows():
        sign = '+' if r['coefficient'] > 0 else '-'
        log.info(f'  {sign} {r["feature"]:<35} {r["coefficient"]:>+.4f}')

    artifact = {
        'model': model,
        'scaler': scaler,
        'feature_names': feature_cols,
        'metrics': {'roc_auc': roc, 'pr_auc': pr},
    }
    joblib.dump(artifact, PROCESSED_DIR / 'pd_model.joblib')
    log.info(f'Saved -> {PROCESSED_DIR / "pd_model.joblib"}')

    # Score every loan and persist
    all_scores = model.predict_proba(scaler.transform(X.values))[:, 1]
    df_scored = df[['loan_id']].copy()
    df_scored['pd_predicted'] = all_scores.round(4)
    df_scored.to_csv(PROCESSED_DIR / 'pd_scores.csv', index=False)
    log.info(f'Saved scores for {len(df_scored):,} loans -> pd_scores.csv')

    return artifact


# ============================================================
# 3. IFRS 9 ECL Staging
# ============================================================

def compute_ifrs9_staging() -> pd.DataFrame:
    """
    Assign each loan to IFRS 9 Stage 1 / 2 / 3 and compute ECL.

    Staging logic (simplified — production banks use bespoke triggers):
    - Stage 3: defaulted OR DPD >= 90
    - Stage 2: DPD between 30 and 89, OR PD has more than doubled since
              origination (using `pd_at_origination` vs predicted PD)
    - Stage 1: everything else

    LGD assumptions (typical retail-banking ranges):
    - personal     : 60%
    - auto         : 35% (collateral)
    - mortgage     : 20% (real estate collateral)
    - credit_line  : 75% (unsecured, hard to recover)
    """
    log.info('Computing IFRS 9 staging and ECL...')

    loans = pd.read_csv(RAW_DIR / 'loans.csv', parse_dates=['origination_date', 'default_date'])
    pd_scores = pd.read_csv(PROCESSED_DIR / 'pd_scores.csv')
    df = loans.merge(pd_scores, on='loan_id', how='left')
    df['pd_predicted'] = df['pd_predicted'].fillna(df['pd_at_origination'])

    # Stage assignment
    pd_doubled = df['pd_predicted'] >= (df['pd_at_origination'] * 2)
    df['stage'] = np.where(
        (df['status'] == 'defaulted') | (df['days_past_due'] >= 90), 3,
        np.where(
            (df['days_past_due'].between(30, 89)) | pd_doubled, 2, 1
        )
    )

    # LGD by product
    LGD_MAP = {'personal': 0.60, 'auto': 0.35, 'mortgage': 0.20, 'credit_line': 0.75}
    df['lgd'] = df['product_type'].map(LGD_MAP).fillna(0.50)

    # EAD ≈ outstanding principal. For simplicity, current principal scales with
    # remaining term proportion. Defaulted loans -> full remaining at default time.
    df['ead'] = df['principal_brl']  # conservative simplification

    # ECL — Stage 1: 12-month PD; Stage 2 & 3: lifetime PD ≈ predicted PD scaled
    # by term coverage. Cap at EAD: by construction, expected loss cannot exceed
    # exposure (this is a hard constraint from the IFRS 9 standard).
    df['lifetime_factor'] = (df['term_months'] / 12).clip(upper=5)
    raw_ecl = np.where(
        df['stage'] == 1,
        df['pd_predicted'] * df['lgd'] * df['ead'],
        df['pd_predicted'] * df['lifetime_factor'] * df['lgd'] * df['ead'],
    )
    df['ecl_brl'] = np.minimum(raw_ecl, df['ead']).round(2)

    summary = df.groupby('stage').agg(
        n_loans=('loan_id', 'count'),
        total_ead=('ead', 'sum'),
        total_ecl=('ecl_brl', 'sum'),
        avg_pd=('pd_predicted', 'mean'),
    ).round(2)
    summary['coverage_ratio_%'] = (summary['total_ecl'] / summary['total_ead'] * 100).round(2)
    summary['ead_share_%'] = (summary['total_ead'] / summary['total_ead'].sum() * 100).round(2)

    log.info('IFRS 9 stage breakdown:')
    print(summary.to_string())

    out_path = PROCESSED_DIR / 'ifrs9_staging.csv'
    df[['loan_id', 'product_type', 'stage', 'pd_predicted', 'lgd', 'ead', 'ecl_brl',
        'days_past_due', 'status']].to_csv(out_path, index=False)
    log.info(f'\nSaved staged loans -> {out_path}')
    return summary


if __name__ == '__main__':
    df = build_pd_feature_table()
    train_pd_model(df)
    compute_ifrs9_staging()
