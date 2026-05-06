"""Static charts for README."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

IMG = Path('/home/claude/bank-risk-analytics/images')
RAW = Path('/home/claude/bank-risk-analytics/data/raw')
PROC = Path('/home/claude/bank-risk-analytics/data/processed')
IMG.mkdir(exist_ok=True)

sns.set_style('whitegrid')
plt.rcParams.update({
    'figure.dpi': 100, 'savefig.dpi': 150, 'savefig.bbox': 'tight',
    'font.size': 10, 'axes.titleweight': 'bold', 'axes.titlesize': 13,
})


def plot_credit_portfolio():
    """Credit portfolio composition by stage and product."""
    staging = pd.read_csv(PROC / 'ifrs9_staging.csv')

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # IFRS 9 stages
    stage_summary = staging.groupby('stage').agg(
        ead=('ead', 'sum'),
        ecl=('ecl_brl', 'sum'),
    ).reset_index()
    stage_summary['stage_label'] = stage_summary['stage'].map({
        1: 'Stage 1\n(Performing)', 2: 'Stage 2\n(SICR)', 3: 'Stage 3\n(Defaulted)'
    })

    colors = ['#16a34a', '#f59e0b', '#dc2626']
    x = np.arange(len(stage_summary))
    width = 0.35

    axes[0].bar(x - width/2, stage_summary['ead'] / 1e6, width,
                label='EAD (Exposure)', color=colors)
    axes[0].bar(x + width/2, stage_summary['ecl'] / 1e6, width,
                label='ECL (Provision)', color=colors, alpha=0.4, hatch='//')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(stage_summary['stage_label'])
    axes[0].set_ylabel('BRL Millions')
    axes[0].set_title('IFRS 9 — EAD vs ECL by Stage')
    axes[0].legend()

    # Default rate by product
    loans = pd.read_csv(RAW / 'loans.csv')
    default_by_prod = loans.groupby('product_type').agg(
        n_loans=('loan_id', 'count'),
        n_default=('status', lambda s: (s == 'defaulted').sum()),
    )
    default_by_prod['default_rate_pct'] = (
        default_by_prod['n_default'] / default_by_prod['n_loans'] * 100
    ).round(2)
    default_by_prod = default_by_prod.sort_values('default_rate_pct', ascending=True)

    axes[1].barh(default_by_prod.index, default_by_prod['default_rate_pct'],
                 color=['#16a34a', '#84cc16', '#f59e0b', '#dc2626'])
    axes[1].set_title('Default Rate by Product Type')
    axes[1].set_xlabel('Default Rate (%)')
    for i, v in enumerate(default_by_prod['default_rate_pct']):
        axes[1].text(v + 0.3, i, f'{v:.1f}%', va='center', fontsize=9)

    plt.tight_layout()
    plt.savefig(IMG / 'credit_portfolio.png')
    plt.close()
    print('saved credit_portfolio.png')


def plot_fraud_patterns():
    """Visualize fraud patterns vs legitimate transactions."""
    tx = pd.read_csv(RAW / 'transactions.csv', parse_dates=['transaction_datetime'])
    tx['hour'] = tx['transaction_datetime'].dt.hour

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Hour distribution: fraud vs legit
    hourly = tx.groupby(['hour', 'is_fraud']).size().unstack(fill_value=0)
    hourly_pct = hourly.div(hourly.sum(axis=0), axis=1) * 100

    axes[0].plot(hourly_pct.index, hourly_pct[0], label='Legitimate',
                 color='#2563eb', linewidth=2.5, marker='o')
    axes[0].plot(hourly_pct.index, hourly_pct[1], label='Fraud',
                 color='#dc2626', linewidth=2.5, marker='s')
    axes[0].set_title('Transaction Distribution by Hour')
    axes[0].set_xlabel('Hour of Day')
    axes[0].set_ylabel('% of Transactions')
    axes[0].legend()
    axes[0].set_xticks(range(0, 24, 2))

    # Amount distribution: fraud vs legit (log scale)
    legit = np.log1p(tx[tx['is_fraud'] == 0]['amount_brl'])
    fraud = np.log1p(tx[tx['is_fraud'] == 1]['amount_brl'])

    axes[1].hist(legit, bins=60, alpha=0.6, color='#2563eb', label='Legitimate', density=True)
    axes[1].hist(fraud, bins=60, alpha=0.6, color='#dc2626', label='Fraud', density=True)
    axes[1].set_title('Transaction Amount Distribution (log-scaled)')
    axes[1].set_xlabel('log(Amount + 1)')
    axes[1].set_ylabel('Density')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(IMG / 'fraud_patterns.png')
    plt.close()
    print('saved fraud_patterns.png')


def plot_risk_distribution():
    """Bureau score distribution and risk band breakdown."""
    customers = pd.read_csv(RAW / 'customers.csv')

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(customers['bureau_score'], bins=50, color='#2563eb',
                 edgecolor='white')
    axes[0].axvline(customers['bureau_score'].mean(), color='#dc2626',
                    linestyle='--', linewidth=2,
                    label=f"Mean: {customers['bureau_score'].mean():.0f}")
    axes[0].set_title('Customer Bureau Score Distribution')
    axes[0].set_xlabel('Bureau Score (0-1000)')
    axes[0].set_ylabel('Number of Customers')
    axes[0].legend()

    band_counts = customers['risk_band'].value_counts().sort_index()
    band_colors = {'A': '#16a34a', 'B': '#84cc16', 'C': '#f59e0b',
                   'D': '#ea580c', 'E': '#dc2626'}
    colors = [band_colors[b] for b in band_counts.index]

    axes[1].bar(band_counts.index, band_counts.values, color=colors)
    axes[1].set_title('Customers by Risk Band')
    axes[1].set_xlabel('Risk Band (A=lowest risk, E=highest)')
    axes[1].set_ylabel('Number of Customers')
    for i, v in enumerate(band_counts.values):
        axes[1].text(i, v + 100, f'{v:,}', ha='center', fontsize=9)

    plt.tight_layout()
    plt.savefig(IMG / 'risk_distribution.png')
    plt.close()
    print('saved risk_distribution.png')


def plot_revenue_concentration():
    """Lorenz curve of revenue concentration (Pareto)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'customer'))
    from customer.customer_analytics import load_data, revenue_per_customer

    data = load_data()
    rev = revenue_per_customer(data).sort_values('total_revenue_brl', ascending=False)
    rev['cum_revenue_pct'] = (rev['total_revenue_brl'].cumsum()
                              / rev['total_revenue_brl'].sum() * 100)
    rev['cum_customer_pct'] = np.arange(1, len(rev) + 1) / len(rev) * 100

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(rev['cum_customer_pct'], rev['cum_revenue_pct'],
            color='#2563eb', linewidth=2.5)
    ax.fill_between(rev['cum_customer_pct'], rev['cum_revenue_pct'],
                     rev['cum_customer_pct'], alpha=0.2, color='#2563eb')
    ax.plot([0, 100], [0, 100], color='#9ca3af', linestyle='--', label='Equal distribution')

    # Annotate top 20%
    top20_rev = rev[rev['cum_customer_pct'] <= 20]['cum_revenue_pct'].iloc[-1]
    ax.axvline(20, color='#dc2626', linestyle=':', alpha=0.7)
    ax.annotate(f'Top 20% of customers\ngenerate {top20_rev:.0f}% of revenue',
                xy=(20, top20_rev), xytext=(35, 60),
                arrowprops=dict(arrowstyle='->', color='#dc2626'),
                fontsize=11, color='#dc2626', fontweight='bold')

    ax.set_title('Revenue Concentration (Lorenz Curve)')
    ax.set_xlabel('Cumulative % of Customers')
    ax.set_ylabel('Cumulative % of Revenue')
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(IMG / 'revenue_concentration.png')
    plt.close()
    print('saved revenue_concentration.png')


if __name__ == '__main__':
    plot_credit_portfolio()
    plot_fraud_patterns()
    plot_risk_distribution()
    plot_revenue_concentration()
