import numpy as np
import pandas as pd
from scipy.optimize import linprog


def optimize_gateway_routing(
    df: pd.DataFrame,
    min_sla: float = 0.935,
    max_share_cap: float = 0.45,
    min_share_floor: float = 0.05,
    evaluation_start_day: int = 18,
) -> tuple[pd.DataFrame, dict]:
    """
    Solve a constrained linear program to find the cost-minimizing traffic
    allocation across payment gateways subject to minimum approval-rate SLA
    and per-gateway capacity bounds.
    """
    recent = df[df["day"] >= evaluation_start_day]

    stats = (
        recent.groupby("gateway", as_index=False)
        .agg(
            tx_count=("tx_id", "count"),
            approval_rate=("is_approved", "mean"),
            approved_vol=("approved_volume_usd", "sum"),
            total_fees=("processing_fee_usd", "sum"),
        )
        .sort_values("gateway")
        .reset_index(drop=True)
    )

    stats["fee_rate"] = stats["total_fees"] / stats["approved_vol"]
    stats["current_share"] = stats["tx_count"] / stats["tx_count"].sum()

    n_gw = len(stats)
    c = stats["fee_rate"].to_numpy()
    p = stats["approval_rate"].to_numpy()

    # Inequality constraint: sum(p_i * w_i) >= min_sla  ==>  -sum(p_i * w_i) <= -min_sla
    A_ub = np.array([-p])
    b_ub = np.array([-min_sla])

    # Equality constraint: sum(w_i) == 1.0
    A_eq = np.ones((1, n_gw))
    b_eq = np.array([1.0])

    # Per-gateway traffic share bounds
    bounds = [(min_share_floor, max_share_cap) for _ in range(n_gw)]

    result = linprog(
        c=c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
    )

    if not result.success:
        raise RuntimeError(f"Routing optimization infeasible: {result.message}")

    stats["optimal_share"] = np.round(result.x, 4)
    stats["current_share_pct"] = (stats["current_share"] * 100).round(2)
    stats["optimal_share_pct"] = (stats["optimal_share"] * 100).round(2)
    stats["share_delta_pct"] = (stats["optimal_share_pct"] - stats["current_share_pct"]).round(2)
    stats["approval_rate_pct"] = (stats["approval_rate"] * 100).round(2)
    stats["effective_bps"] = (stats["fee_rate"] * 10_000).round(1)

    total_monthly_vol = float(df["amount_usd"].sum())
    cur_fee_rate = float((stats["current_share"] * stats["fee_rate"]).sum())
    opt_fee_rate = float((stats["optimal_share"] * stats["fee_rate"]).sum())
    cur_sla = float((stats["current_share"] * stats["approval_rate"]).sum())
    opt_sla = float((stats["optimal_share"] * stats["approval_rate"]).sum())

    kpis = {
        "current_blended_bps": round(cur_fee_rate * 10_000, 1),
        "optimal_blended_bps": round(opt_fee_rate * 10_000, 1),
        "bps_saved": round((cur_fee_rate - opt_fee_rate) * 10_000, 1),
        "current_sla_pct": round(cur_sla * 100, 2),
        "optimal_sla_pct": round(opt_sla * 100, 2),
        "monthly_fee_savings_usd": round((cur_fee_rate - opt_fee_rate) * total_monthly_vol, 2),
    }

    return stats, kpis
