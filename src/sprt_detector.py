import numpy as np
import pandas as pd


def run_sprt_on_segment( #Function ki definition jo kisi ek payment segment (maslan Checkout.com + Visa) par SPRT math chalayeg
    #for example we send a data of 1,0,1,1,1,0,0,1 like
    outcomes: np.ndarray,
    p0: float = 0.935,
    p1: float = 0.860,
    alpha: float = 0.01,
    beta: float = 0.05,
) -> tuple[np.ndarray, float, list[int]]:
    """
    Run Page's CUSUM-SPRT (Sequential Probability Ratio Test) on a binary
    stream of payment outcomes (1 = Approved, 0 = Declined).
    """
    upper_bound = float(np.log((1.0 - beta) / alpha))

    # Log-likelihood increments for Bernoulli outcomes
    inc_success = float(np.log(p1 / p0))
    inc_failure = float(np.log((1.0 - p1) / (1.0 - p0)))

    # Vectorized mapping: every 1 gets inc_success, every 0 gets inc_failure
    increments = np.where(outcomes == 1, inc_success, inc_failure)

    n = len(outcomes)
    llr_trace = np.zeros(n, dtype=float)
    alert_indices = []
    current_llr = 0.0

    for i, step_score in enumerate(increments):
        current_llr += step_score
        if current_llr < 0.0:
            current_llr = 0.0
        llr_trace[i] = current_llr

        if current_llr >= upper_bound:
            alert_indices.append(i)
            current_llr = 0.0  # Reset after triggering alert

    return llr_trace, upper_bound, alert_indices


def scan_all_segments(df: pd.DataFrame) -> pd.DataFrame:
    """
    Scan every (Gateway x Card Network) corridor sequentially and summarize
    SPRT degradation alerts and first detection timestamps.
    """
    results = []

    for (gateway, network), group in df.groupby(["gateway", "card_network"], sort=False):
        group_sorted = group.sort_values("timestamp").reset_index(drop=True)
        outcomes = group_sorted["is_approved"].to_numpy()

        llr_trace, upper_bound, alerts = run_sprt_on_segment(outcomes)
        group_sorted["llr"] = llr_trace

        post_day18_alerts = [idx for idx in alerts if group_sorted.loc[idx, "day"] >= 18]
        first_alert_time = (
            group_sorted.loc[post_day18_alerts[0], "timestamp"] if post_day18_alerts else pd.NaT
        )

        results.append({
            "gateway": gateway,
            "card_network": network,
            "total_tx": len(group_sorted),
            "total_alerts": len(alerts),
            "day18_plus_alerts": len(post_day18_alerts),
            "first_day18_alert_ts": first_alert_time,
            "max_llr_score": round(float(llr_trace.max()), 2),
            "alert_threshold": round(upper_bound, 2),
        })

    return pd.DataFrame(results).sort_values("day18_plus_alerts", ascending=False).reset_index(drop=True)
