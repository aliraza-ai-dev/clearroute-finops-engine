import numpy as np
import pandas as pd


def compute_leakage_waterfall(df: pd.DataFrame, optimization_kpis: dict) -> pd.DataFrame:
    """
    Build an executive FinOps Waterfall Bridge decomposing Gross Attempted Volume
    into Failed Authorization Loss, Excess Outage Loss, FX Spread Cost,
    Base Processing Cost, Net Settled Revenue, and Recoverable Lift.
    """
    gross_volume = float(df["amount_usd"].sum())
    total_declined = float(df["declined_volume_usd"].sum())
    total_fees = float(df["processing_fee_usd"].sum())

    # Isolate excess decline loss caused specifically by Checkout.com + Visa outage (Day 18+)
    co_visa = df[(df["gateway"] == "Checkout.com") & (df["card_network"] == "Visa")]
    pre_outage = co_visa[co_visa["day"] < 18]
    post_outage = co_visa[co_visa["day"] >= 18]

    healthy_decline_rate = 1.0 - float(pre_outage["is_approved"].mean())
    post_decline_rate = 1.0 - float(post_outage["is_approved"].mean())
    excess_decline_rate = max(0.0, post_decline_rate - healthy_decline_rate)

    outage_excess_loss = float(post_outage["amount_usd"].sum()) * excess_decline_rate
    baseline_decline_loss = total_declined - outage_excess_loss

    # Estimate Cross-Border FX Spread Cost (~95 bps blended incremental spread on cross-border approved vol)
    xb_approved_vol = float(df[df["is_cross_border"] == 1]["approved_volume_usd"].sum())
    fx_spread_cost = xb_approved_vol * 0.0095
    base_processing_cost = max(0.0, total_fees - fx_spread_cost)

    net_settled_revenue = gross_volume - total_declined - total_fees
    fee_optimization_lift = float(optimization_kpis["monthly_fee_savings_usd"])
    total_recoverable_lift = outage_excess_loss + fee_optimization_lift

    waterfall_rows = [
        {"stage": "1. Gross Attempted Volume", "amount_usd": round(gross_volume, 2), "measure": "absolute"},
        {"stage": "2. Baseline Decline Loss", "amount_usd": round(-baseline_decline_loss, 2), "measure": "relative"},
        {"stage": "3. Day 18+ Outage Loss", "amount_usd": round(-outage_excess_loss, 2), "measure": "relative"},
        {"stage": "4. Base Processing Fees", "amount_usd": round(-base_processing_cost, 2), "measure": "relative"},
        {"stage": "5. Cross-Border FX Spread", "amount_usd": round(-fx_spread_cost, 2), "measure": "relative"},
        {"stage": "6. Current Net Settled", "amount_usd": round(net_settled_revenue, 2), "measure": "total"},
        {"stage": "7. Recoverable FinOps Lift", "amount_usd": round(total_recoverable_lift, 2), "measure": "relative"},
    ]

    return pd.DataFrame(waterfall_rows)
