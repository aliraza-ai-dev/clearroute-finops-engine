import numpy as np
import pandas as pd
from src.sprt_detector import run_sprt_on_segment
from src.routing_optimizer import optimize_gateway_routing


def test_sprt_detects_degradation():
    # Healthy stream (95% approval) should trigger 0 alerts
    rng = np.random.default_rng(7)
    healthy = (rng.random(500) < 0.95).astype(int)
    _, _, healthy_alerts = run_sprt_on_segment(healthy)
    assert len(healthy_alerts) == 0, "SPRT fired false alarm on healthy stream"

    # Degraded stream (80% approval) must trigger alert
    degraded = (rng.random(500) < 0.80).astype(int)
    _, _, degraded_alerts = run_sprt_on_segment(degraded)
    assert len(degraded_alerts) > 0, "SPRT failed to detect degraded stream"


def test_optimizer_respects_sla_and_sum():
    mock_df = pd.DataFrame({
        "tx_id": [f"T{i}" for i in range(400)],
        "day": [20] * 400,
        "gateway": ["Adyen"] * 100 + ["Stripe"] * 100 + ["Checkout.com"] * 100 + ["Network_Intl"] * 100,
        "is_approved": [1]*95 + [0]*5 + [1]*94 + [0]*6 + [1]*88 + [0]*12 + [1]*92 + [0]*8,
        "amount_usd": [100.0] * 400,
        "approved_volume_usd": [100.0]*95 + [0.0]*5 + [100.0]*94 + [0.0]*6 + [100.0]*88 + [0.0]*12 + [100.0]*92 + [0.0]*8,
        "processing_fee_usd": [2.0] * 400,
    })
    routing_df, kpis = optimize_gateway_routing(mock_df, min_sla=0.935)
    assert np.isclose(routing_df["optimal_share"].sum(), 1.0, atol=1e-3), "Weights must sum to 1.0"
    assert kpis["optimal_sla_pct"] >= 93.5, "Optimizer violated minimum SLA"
