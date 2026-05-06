"""
Fraud Detection Module
======================
Two-stage fraud-detection pipeline used in retail banking:

1. Rule-based engine (interpretable, explainable to compliance)
   - High-amount transactions
   - Transactions in high-risk countries
   - Overnight transactions
   - Velocity patterns (multiple tx in <5 min)

2. Machine-learning model (Random Forest)
   - Trained on the labeled fraud dataset
   - Captures patterns the rules don't see
   - Outputs a fraud probability per transaction

The two scores are combined into a single fraud_risk_score (0-100)
that powers the analyst review queue.

Production note
---------------
In a real bank, this would feed an online scoring service (sub-100ms
latency) and integrate with case management. Here we do batch scoring
for portfolio-level reporting.
"""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, roc_auc_score)
from sklearn.model_selection import train_test_split

DATA_DIR = Path('/home/claude/bank-risk-analytics/data')
RAW_DIR = DATA_DIR / 'raw'
PROCESSED_DIR = DATA_DIR / 'processed'

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(message)s', datefmt='%H:%M:%S')
log = logging.getLogger('fraud')


# ============================================================
# 1. Rule-based fraud engine
# ============================================================

HIGH_RISK_COUNTRIES = {'RU', 'CN', 'NG', 'UA', 'IN'}

def apply_fraud_rules(tx: pd.DataFrame) -> pd.DataFrame:
    """
    Apply transparent rule-based fraud flags.

    Each rule outputs a 0/1 column. The total `rule_score` is the sum
    of triggered rules (more rules triggered = higher suspicion).
    """
    tx = tx.copy()
    tx['transaction_datetime'] = pd.to_datetime(tx['transaction_datetime'])

    # Sort for velocity calculation
    tx = tx.sort_values(['account_id', 'transaction_datetime']).reset_index(drop=True)

    # Rule 1: high amount (above 99th percentile of category)
    threshold = tx.groupby('merchant_category')['amount_brl'].transform(
        lambda s: s.quantile(0.99)
    )
    tx['rule_high_amount'] = (tx['amount_brl'] > threshold).astype(int)

    # Rule 2: foreign high-risk country
    tx['rule_foreign_geo'] = tx['merchant_country'].isin(HIGH_RISK_COUNTRIES).astype(int)

    # Rule 3: overnight (00:00-05:59)
    tx['rule_overnight'] = tx['transaction_datetime'].dt.hour.between(0, 5).astype(int)

    # Rule 4: velocity — 3+ transactions in same account within 5 min
    tx['minutes_since_prev'] = (
        tx.groupby('account_id')['transaction_datetime']
          .diff()
          .dt.total_seconds() / 60
    )
    tx['rule_velocity'] = (
        (tx['minutes_since_prev'] <= 5)
        & (tx.groupby('account_id')['minutes_since_prev']
              .shift(-1).fillna(99) <= 5)
    ).astype(int)

    # Aggregate
    rule_cols = ['rule_high_amount', 'rule_foreign_geo', 'rule_overnight', 'rule_velocity']
    tx['rule_score'] = tx[rule_cols].sum(axis=1)

    return tx


# ============================================================
# 2. Feature engineering for ML model
# ============================================================

def build_fraud_features(tx: pd.DataFrame) -> pd.DataFrame:
    """Engineer behavioral features for ML fraud model."""
    tx = tx.copy()
    tx['transaction_datetime'] = pd.to_datetime(tx['transaction_datetime'])
    tx['hour'] = tx['transaction_datetime'].dt.hour
    tx['day_of_week'] = tx['transaction_datetime'].dt.dayofweek
    tx['is_weekend'] = (tx['day_of_week'] >= 5).astype(int)
    tx['is_overnight'] = tx['hour'].between(0, 5).astype(int)
    tx['is_foreign'] = (tx['merchant_country'] != 'BR').astype(int)
    tx['is_high_risk_country'] = tx['merchant_country'].isin(HIGH_RISK_COUNTRIES).astype(int)
    tx['log_amount'] = np.log1p(tx['amount_brl'])

    # Account-level rolling stats (last 30 days behavior)
    tx = tx.sort_values(['account_id', 'transaction_datetime'])
    tx['amount_z_account'] = (
        tx.groupby('account_id')['amount_brl']
          .transform(lambda s: (s - s.expanding().mean()) / s.expanding().std().replace(0, 1))
    ).fillna(0)

    return tx


# ============================================================
# 3. ML model training
# ============================================================

def train_fraud_model(tx: pd.DataFrame) -> dict:
    """Train Random Forest fraud classifier."""
    log.info(f'Training set: {len(tx):,} transactions, {tx["is_fraud"].sum():,} fraud '
             f'({tx["is_fraud"].mean() * 100:.2f}%)')

    feature_cols = [
        'amount_brl', 'log_amount', 'hour', 'day_of_week', 'is_weekend',
        'is_overnight', 'is_foreign', 'is_high_risk_country',
        'amount_z_account',
    ]
    cat_cols = ['merchant_category', 'channel']

    df = tx[feature_cols + cat_cols + ['is_fraud']].copy()
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    X = df.drop(columns=['is_fraud'])
    y = df['is_fraud']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    log.info('Fitting Random Forest (class_weight=balanced)...')
    model = RandomForestClassifier(
        n_estimators=120, max_depth=14, min_samples_leaf=20,
        class_weight='balanced', n_jobs=-1, random_state=42
    )
    model.fit(X_train, y_train)

    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    roc = roc_auc_score(y_test, y_proba)
    pr = average_precision_score(y_test, y_proba)
    log.info(f'ROC-AUC : {roc:.4f}')
    log.info(f'PR-AUC  : {pr:.4f}')
    log.info('Confusion matrix:')
    cm = confusion_matrix(y_test, y_pred)
    print(f'                 Pred Legit   Pred Fraud')
    print(f'  Actual Legit   {cm[0, 0]:>10}   {cm[0, 1]:>10}')
    print(f'  Actual Fraud   {cm[1, 0]:>10}   {cm[1, 1]:>10}')
    log.info('Classification report:')
    print(classification_report(y_test, y_pred, target_names=['Legit', 'Fraud']))

    # Feature importances
    importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    log.info('Top 10 feature importances:')
    for name, imp in importances.head(10).items():
        log.info(f'  {name:<40} {imp:.4f}')

    artifact = {
        'model': model,
        'feature_names': X.columns.tolist(),
        'metrics': {'roc_auc': roc, 'pr_auc': pr},
    }
    joblib.dump(artifact, PROCESSED_DIR / 'fraud_model.joblib')
    log.info(f'Saved -> {PROCESSED_DIR / "fraud_model.joblib"}')

    return artifact


def run_pipeline():
    """Full fraud detection pipeline: rules → features → model."""
    log.info('Loading transactions...')
    tx = pd.read_csv(RAW_DIR / 'transactions.csv', parse_dates=['transaction_datetime'])

    log.info('Applying rule-based engine...')
    tx = apply_fraud_rules(tx)
    log.info(f'  rule_score distribution:')
    print(tx['rule_score'].value_counts().sort_index().to_string())
    log.info(f'  rules flag {(tx["rule_score"] > 0).sum():,} transactions '
             f'({(tx["rule_score"] > 0).mean() * 100:.2f}%)')

    log.info('Engineering ML features...')
    tx = build_fraud_features(tx)

    train_fraud_model(tx)


if __name__ == '__main__':
    run_pipeline()
