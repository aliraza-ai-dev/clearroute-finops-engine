import os
import numpy as np
import pandas as pd


def generate_payment_logs(n_rows: int = 250_000, seed: int = 42) -> pd.DataFrame:
    """
    Generate realistic multi-gateway payment authorization & fee logs
    with an injected silent gateway degradation event starting on Day 18.
    """
    rng = np.random.default_rng(seed)

    # 1. Timestamps across 30 days
    start_ts = pd.Timestamp("2026-10-01 00:00:00")
    seconds_offset = np.sort(rng.integers(0, 30 * 86400, size=n_rows))
    timestamps = start_ts + pd.to_timedelta(seconds_offset, unit="s")
    day_num = (seconds_offset // 86400) + 1

    # 2. Transaction Amount (Log-Normal Distribution, clipped between $5 and $5000)
    amounts = np.round(rng.lognormal(mean=4.1, sigma=0.85, size=n_rows), 2)
    amounts = np.clip(amounts, 5.0, 5000.0)

    # 3. Categorical Dimensions (Gateways, Card Networks, Currencies)
    gateways = rng.choice(
        ["Stripe", "Adyen", "Checkout.com", "Network_Intl"],
        size=n_rows,
        p=[0.35, 0.30, 0.20, 0.15]
    )
    card_networks = rng.choice(
        ["Visa", "Mastercard", "Amex"],
        size=n_rows,
        p=[0.55, 0.35, 0.10]
    )
    currencies = rng.choice(
        ["USD", "EUR", "GBP", "QAR"],
        size=n_rows,
        p=[0.50, 0.22, 0.15, 0.13]
    )
    is_cross_border = (currencies != "USD").astype(int)

    # 4. Baseline Approval Probabilities
    base_prob = np.full(n_rows, 0.945)
    base_prob[gateways == "Adyen"] = 0.952
    base_prob[gateways == "Checkout.com"] = 0.940
    base_prob[gateways == "Network_Intl"] = 0.928
    base_prob[card_networks == "Amex"] -= 0.015
    base_prob[is_cross_border == 1] -= 0.012

    # 5. Inject Silent Gateway Degradation on Day 18+ (Checkout.com + Visa drops by 8.5%)
    degradation_mask = (day_num >= 18) & (gateways == "Checkout.com") & (card_networks == "Visa")
    base_prob[degradation_mask] -= 0.085

    # 6. Bernoulli Trials for Authorization Outcome (1 = Approved, 0 = Declined)
    is_approved = (rng.random(n_rows) < base_prob).astype(int)

    # 7. Gateway Fee & FX Spread Calculation
    pct_fee_map = {"Stripe": 0.0185, "Adyen": 0.0155, "Checkout.com": 0.0165, "Network_Intl": 0.0145}
    fixed_fee_map = {"Stripe": 0.25, "Adyen": 0.18, "Checkout.com": 0.20, "Network_Intl": 0.15}
    fx_spread_map = {"Stripe": 0.0120, "Adyen": 0.0065, "Checkout.com": 0.0080, "Network_Intl": 0.0110}

    pct_fee = pd.Series(gateways).map(pct_fee_map).to_numpy()
    fixed_fee = pd.Series(gateways).map(fixed_fee_map).to_numpy()
    fx_spread = pd.Series(gateways).map(fx_spread_map).to_numpy() * is_cross_border

    processing_fee = np.where(
        is_approved == 1,
        np.round(amounts * (pct_fee + fx_spread) + fixed_fee, 4),
        0.05
    )

    df = pd.DataFrame({
        "tx_id": [f"TXN_{i:07d}" for i in range(1, n_rows + 1)],
        "timestamp": timestamps,
        "day": day_num,
        "gateway": gateways,
        "card_network": card_networks,
        "currency": currencies,
        "is_cross_border": is_cross_border,
        "amount_usd": amounts,
        "is_approved": is_approved,
        "processing_fee_usd": processing_fee,
    })
    return df


if __name__ == "__main__":
    os.makedirs("data/processed", exist_ok=True)
    df_logs = generate_payment_logs(n_rows=250_000, seed=42)
    output_path = "data/processed/payment_logs.parquet"
    df_logs.to_parquet(output_path, index=False)
    print(f"Saved {len(df_logs):,} rows to {output_path}")
