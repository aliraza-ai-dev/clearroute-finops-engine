import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from src.data_generator import generate_payment_logs
from src.ingestion import load_and_enrich_logs, compute_gateway_scorecard, compute_corridor_matrix
from src.sprt_detector import run_sprt_on_segment, scan_all_segments
from src.routing_optimizer import optimize_gateway_routing
from src.leakage_bridge import compute_leakage_waterfall

st.set_page_config(
    page_title="ClearRoute FinOps | Institutional Payment Routing Command Center",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# High-Impact Institutional FinTech Dark CSS
st.markdown("""
<style>
    .stApp {
        background: radial-gradient(circle at 15% 10%, #0F172A 0%, #050811 100%);
        color: #F8FAFC;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #090E1A 0%, #0B1221 100%);
        border-right: 1px solid #1E293B;
    }
    /* Custom Glassmorphic KPI Cards */
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(17, 24, 39, 0.92), rgba(15, 23, 42, 0.85));
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-top: 3px solid #0EA5E9;
        padding: 16px 18px;
        border-radius: 12px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    div[data-testid="stMetric"]:hover {
        border-color: #38BDF8;
        transform: translateY(-2px);
    }
    div[data-testid="stMetric"] label {
        color: #94A3B8 !important;
        font-size: 0.80rem !important;
        font-weight: 700 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    div[data-testid="stMetricValue"] {
        color: #F8FAFC !important;
        font-size: 1.70rem !important;
        font-weight: 800 !important;
    }
    /* Styled Navigation Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
        background: rgba(15, 23, 42, 0.9);
        padding: 8px;
        border-radius: 12px;
        border: 1px solid #1E293B;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 10px 22px;
        color: #94A3B8;
        font-weight: 600;
        font-size: 0.92rem;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #0284C7 0%, #38BDF8 100%) !important;
        color: #040812 !important;
        font-weight: 700 !important;
        box-shadow: 0 0 16px rgba(56, 189, 248, 0.45);
    }
    /* Hero Command Header */
    .hero-card {
        background: linear-gradient(105deg, rgba(2, 132, 199, 0.22) 0%, rgba(15, 23, 42, 0.85) 55%, rgba(16, 185, 129, 0.12) 100%);
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-radius: 14px;
        padding: 20px 26px;
        margin-bottom: 18px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .status-pill {
        background: rgba(16, 185, 129, 0.15);
        border: 1px solid #10B981;
        color: #34D399;
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.04em;
    }
    .chart-title {
        font-size: 1.02rem;
        font-weight: 700;
        color: #E2E8F0;
        margin-bottom: 6px;
        padding-left: 10px;
        border-left: 3px solid #0EA5E9;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def get_dataset() -> pd.DataFrame:
    parquet_path = "data/processed/payment_logs.parquet"
    if not os.path.exists(parquet_path):
        os.makedirs("data/processed", exist_ok=True)
        raw_df = generate_payment_logs(n_rows=250_000, seed=42)
        raw_df.to_parquet(parquet_path, index=False)
    return load_and_enrich_logs(parquet_path)


df = get_dataset()

# --- SIDEBAR: Command Controls ---
st.sidebar.markdown("## 🎛️ FinOps Policy Engine")
preset = st.sidebar.radio(
    "Optimization Strategy Preset",
    ["Balanced FinOps (93.5% SLA)", "Max Cost Savings (92.8% SLA)", "Strict Bank SLA (94.0% SLA)"],
    index=0,
)

default_sla = 93.5 if "Balanced" in preset else (92.8 if "Cost" in preset else 94.0)
default_cap = 45 if "Balanced" in preset else (55 if "Cost" in preset else 50)

st.sidebar.markdown("---")
target_sla = st.sidebar.slider("Minimum Approval SLA (%)", 91.0, 94.2, default_sla, 0.1) / 100.0
max_cap = st.sidebar.slider("Max Single-Gateway Cap (%)", 35, 70, default_cap, 5) / 100.0
min_floor = st.sidebar.slider("Min Gateway Floor (%)", 0, 15, 5, 1) / 100.0
sprt_alpha = st.sidebar.select_slider("SPRT False-Alarm Risk (α)", options=[0.001, 0.005, 0.01, 0.05], value=0.01)

st.sidebar.markdown("---")
st.sidebar.caption("Engine Stack: Wald CUSUM-SPRT + SciPy HiGHS LP Solver | 250,000 Settlement Logs")

# --- HERO BANNER ---
st.markdown("""
<div class="hero-card">
    <div>
        <h2 style="margin:0; color:#F8FAFC; font-weight:800; letter-spacing:-0.01em;">
            💳 ClearRoute FinOps Command Center
        </h2>
        <p style="margin:4px 0 0 0; color:#94A3B8; font-size:0.93rem;">
            Real-Time Sequential Outage Forensics (Wald's SPRT) & Constrained Linear Programming Routing Optimizer
        </p>
    </div>
    <div class="status-pill">● ENGINE ACTIVE · 250K TXNS</div>
</div>
""", unsafe_allow_html=True)

# --- RUN CORE ENGINES ---
try:
    routing_df, opt_kpis = optimize_gateway_routing(
        df, min_sla=target_sla, max_share_cap=max_cap, min_share_floor=min_floor
    )
    waterfall_df = compute_leakage_waterfall(df, opt_kpis)
    sprt_summary = scan_all_segments(df)
    scorecard_df = compute_gateway_scorecard(df)
    corridor_df = compute_corridor_matrix(df)
except RuntimeError:
    st.error("⚠️ Infeasible LP Constraints: Lower Minimum SLA or raise Max Single-Gateway Cap.")
    st.stop()

# --- 5 EXECUTIVE KPI CARDS ---
gross_vol = df["amount_usd"].sum()
total_leakage = df["declined_volume_usd"].sum() + df["processing_fee_usd"].sum()
recoverable_lift = waterfall_df.loc[waterfall_df["stage"] == "7. Recoverable FinOps Lift", "amount_usd"].values[0]

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Gross Attempted Volume", f"${gross_vol / 1e6:.2f}M", f"{len(df):,} txns")
k2.metric("Total Settlement Leakage", f"${total_leakage / 1e6:.2f}M", f"-{total_leakage / gross_vol * 100:.2f}% gross", delta_color="inverse")
k3.metric("Optimized Approval SLA", f"{opt_kpis['optimal_sla_pct']:.2f}%", f"+{opt_kpis['optimal_sla_pct'] - opt_kpis['current_sla_pct']:.2f}% vs baseline")
k4.metric("Blended Processing Cost", f"{opt_kpis['optimal_blended_bps']:.1f} bps", f"-{opt_kpis['bps_saved']:.1f} bps reduced")
k5.metric("Recoverable FinOps Lift", f"${recoverable_lift:,.0f}/mo", f"${recoverable_lift * 12 / 1e6:.2f}M annualized")

st.write("")

# --- 3 COMMAND TABS ---
tab1, tab2, tab3 = st.tabs([
    "📊 Executive Command Center (4 Charts)",
    "🚨 Outage Forensics & Heatmaps (SPRT)",
    "🌐 Corridor Economics & Export"
])

# ==================== TAB 1: 4 HIGH-IMPACT CHARTS ====================
with tab1:
    r1_c1, r1_c2 = st.columns([1.15, 1])

    with r1_c1:
        st.markdown('<div class="chart-title">1. Settlement Leakage Waterfall Bridge ($ USD)</div>', unsafe_allow_html=True)
        fig_wf = go.Figure(go.Waterfall(
            orientation="v",
            measure=waterfall_df["measure"].tolist(),
            x=["Gross Vol", "Base Declines", "Day 18 Outage", "Base Fees", "FX Spread", "Net Settled", "FinOps Lift"],
            y=waterfall_df["amount_usd"].tolist(),
            textposition="outside",
            text=[f"${abs(v)/1e6:.2f}M" if abs(v) >= 1e6 else f"${abs(v)/1e3:.0f}K" for v in waterfall_df["amount_usd"]],
            connector={"line": {"color": "#334155", "width": 1.5}},
            decreasing={"marker": {"color": "#F43F5E"}},
            increasing={"marker": {"color": "#10B981"}},
            totals={"marker": {"color": "#0EA5E9"}},
        ))
        fig_wf.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(17,24,39,0.75)", plot_bgcolor="rgba(0,0,0,0)",
            height=360, margin=dict(l=15, r=15, t=25, b=15),
            yaxis=dict(title="USD ($)", gridcolor="#1E293B", range=[0, gross_vol * 1.18]),
        )
        st.plotly_chart(fig_wf, use_container_width=True)

    with r1_c2:
        st.markdown('<div class="chart-title">2. LP Optimal Traffic Allocation Shift (%)</div>', unsafe_allow_html=True)
        fig_lp = go.Figure()
        fig_lp.add_trace(go.Bar(
            x=routing_df["gateway"], y=routing_df["current_share_pct"],
            name="Current Share (%)", marker_color="#475569",
            text=routing_df["current_share_pct"].apply(lambda x: f"{x:.1f}%"), textposition="auto"
        ))
        fig_lp.add_trace(go.Bar(
            x=routing_df["gateway"], y=routing_df["optimal_share_pct"],
            name="LP Optimal Share (%)", marker_color="#0EA5E9",
            text=routing_df["optimal_share_pct"].apply(lambda x: f"{x:.1f}%"), textposition="auto"
        ))
        fig_lp.update_layout(
            barmode="group", template="plotly_dark", paper_bgcolor="rgba(17,24,39,0.75)", plot_bgcolor="rgba(0,0,0,0)",
            height=360, margin=dict(l=15, r=15, t=25, b=15),
            yaxis=dict(title="Traffic Share (%)", gridcolor="#1E293B", range=[0, max(routing_df["optimal_share_pct"].max(), 50) + 10]),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_lp, use_container_width=True)

    r2_c1, r2_c2 = st.columns([1.15, 1])

    with r2_c1:
        st.markdown('<div class="chart-title">3. Daily Gateway Approval Rate Trajectory (30-Day Telemetry)</div>', unsafe_allow_html=True)
        daily_gw = df.groupby(["day", "gateway"], as_index=False)["is_approved"].mean()
        daily_gw["approval_pct"] = (daily_gw["is_approved"] * 100).round(2)

        color_map = {"Adyen": "#10B981", "Stripe": "#38BDF8", "Network_Intl": "#A78BFA", "Checkout.com": "#F43F5E"}
        fig_trend = px.line(
            daily_gw, x="day", y="approval_pct", color="gateway",
            color_discrete_map=color_map, markers=True
        )
        fig_trend.add_vline(x=18, line_dash="dash", line_color="#F59E0B", annotation_text="Day 18 Silent Outage")
        fig_trend.update_traces(line=dict(width=2.5), marker=dict(size=5))
        fig_trend.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(17,24,39,0.75)", plot_bgcolor="rgba(0,0,0,0)",
            height=350, margin=dict(l=15, r=15, t=25, b=15),
            xaxis=dict(title="Day of Month (Oct 2026)", gridcolor="#1E293B"),
            yaxis=dict(title="Approval Rate (%)", gridcolor="#1E293B", range=[87, 97]),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title="")
        )
        st.plotly_chart(fig_trend, use_container_width=True)

    with r2_c2:
        st.markdown('<div class="chart-title">4. Gateway Cost vs. Reliability Efficient Frontier</div>', unsafe_allow_html=True)
        fig_bubble = go.Figure()
        for _, row in routing_df.iterrows():
            fig_bubble.add_trace(go.Scatter(
                x=[row["effective_bps"]],
                y=[row["approval_rate_pct"]],
                mode="markers+text",
                name=row["gateway"],
                text=[f"{row['gateway']}<br>({row['effective_bps']} bps, {row['approval_rate_pct']}%)"],
                textposition="top center",
                marker=dict(
                    size=max(24, row["optimal_share_pct"] * 1.1),
                    color=color_map.get(row["gateway"], "#38BDF8"),
                    line=dict(width=2, color="#F8FAFC"),
                    opacity=0.88
                )
            ))
        fig_bubble.add_hline(y=target_sla * 100, line_dash="dot", line_color="#10B981", annotation_text=f"Target SLA ({target_sla*100:.1f}%)")
        fig_bubble.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(17,24,39,0.75)", plot_bgcolor="rgba(0,0,0,0)",
            height=350, margin=dict(l=15, r=15, t=25, b=15),
            xaxis=dict(title="Effective Fee Cost (bps) — Lower is Cheaper", gridcolor="#1E293B", range=[195, 290]),
            yaxis=dict(title="Post-Day 18 Approval Rate (%)", gridcolor="#1E293B", range=[87.5, 96.5]),
            showlegend=False
        )
        st.plotly_chart(fig_bubble, use_container_width=True)

# ==================== TAB 2: SPRT FORENSICS & HEATMAP ====================
with tab2:
    f1, f2, f3 = st.columns([1, 1, 2.2])
    sel_gw = f1.selectbox("Inspect Gateway", sorted(df["gateway"].unique()), index=1)
    sel_card = f2.selectbox("Inspect Card Network", sorted(df["card_network"].unique()), index=2)

    sub = df[(df["gateway"] == sel_gw) & (df["card_network"] == sel_card)].sort_values("timestamp").reset_index(drop=True)
    llr_trace, upper_bound, alerts = run_sprt_on_segment(sub["is_approved"].to_numpy(), alpha=sprt_alpha)
    sub["llr"] = llr_trace
    day18_alerts = [i for i in alerts if sub.loc[i, "day"] >= 18]

    f3.info(
        f"**{sel_gw} × {sel_card} Telemetry:** Total Alerts = **{len(alerts)}** | "
        f"Day 18+ Outage Alerts = **{len(day18_alerts)}** | Wald Boundary = **{upper_bound:.2f}**"
    )

    s_left, s_right = st.columns([1.3, 1])

    with s_left:
        st.markdown('<div class="chart-title">5. Real-Time Wald CUSUM-SPRT Log-Likelihood Curve</div>', unsafe_allow_html=True)
        sub_plot = sub.set_index("timestamp")["llr"].resample("4h").max().reset_index()
        fig_sprt = go.Figure()
        fig_sprt.add_trace(go.Scatter(
            x=sub_plot["timestamp"], y=sub_plot["llr"],
            mode="lines", name="4-Hr Peak CUSUM Score",
            line=dict(color="#38BDF8", width=2.5),
            fill="tozeroy", fillcolor="rgba(56, 189, 248, 0.14)"
        ))
        fig_sprt.add_hline(y=upper_bound, line_dash="dash", line_color="#F43F5E", annotation_text=f"Alert Threshold ({upper_bound:.2f})")
        fig_sprt.add_vline(x="2026-10-18", line_dash="dot", line_color="#F59E0B")
        fig_sprt.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(17,24,39,0.75)", plot_bgcolor="rgba(0,0,0,0)",
            height=370, margin=dict(l=15, r=15, t=25, b=15),
            yaxis=dict(title="Peak Log-Likelihood Score", gridcolor="#1E293B"),
            xaxis=dict(title="Oct 2026 Timeline (Dotted Line = Day 18)", gridcolor="#1E293B")
        )
        st.plotly_chart(fig_sprt, use_container_width=True)

    with s_right:
        st.markdown('<div class="chart-title">6. Post-Day 18 Approval Rate Heatmap (Gateway × Card)</div>', unsafe_allow_html=True)
        heat_df = df[df["day"] >= 18].pivot_table(
            index="gateway", columns="card_network", values="is_approved", aggfunc="mean"
        ) * 100
        fig_heat = px.imshow(
            heat_df.round(2),
            text_auto=True,
            color_continuous_scale=["#F43F5E", "#F59E0B", "#10B981"],
            zmin=85, zmax=96,
            aspect="auto"
        )
        fig_heat.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(17,24,39,0.75)", plot_bgcolor="rgba(0,0,0,0)",
            height=370, margin=dict(l=15, r=15, t=25, b=15),
            xaxis_title="Card Network", yaxis_title="Payment Gateway",
            coloraxis_colorbar=dict(title="Approval %")
        )
        st.plotly_chart(fig_heat, use_container_width=True)

    st.markdown('<div class="chart-title">Sequential Alert Forensics Across All 12 Corridors</div>', unsafe_allow_html=True)
    st.dataframe(sprt_summary, use_container_width=True, hide_index=True)

# ==================== TAB 3: CORRIDOR ECONOMICS & EXPORT ====================
with tab3:
    st.markdown('<div class="chart-title">7. Domestic vs. Cross-Border Effective Fee Comparison (bps)</div>', unsafe_allow_html=True)
    fig_corridor = px.bar(
        corridor_df, x="gateway", y="effective_fee_bps", color="corridor_type",
        barmode="group", text_auto=True,
        color_discrete_map={"Domestic": "#38BDF8", "Cross-Border": "#F59E0B"}
    )
    fig_corridor.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(17,24,39,0.75)", plot_bgcolor="rgba(0,0,0,0)",
        height=340, margin=dict(l=15, r=15, t=25, b=15),
        yaxis=dict(title="Effective Fee (bps)", gridcolor="#1E293B"),
        xaxis=dict(title="Payment Gateway"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title="")
    )
    st.plotly_chart(fig_corridor, use_container_width=True)

    t1, t2 = st.columns(2)
    with t1:
        st.markdown('<div class="chart-title">Gateway Executive Scorecard</div>', unsafe_allow_html=True)
        st.dataframe(scorecard_df, use_container_width=True, hide_index=True)
    with t2:
        st.markdown('<div class="chart-title">Corridor Breakdown Matrix</div>', unsafe_allow_html=True)
        st.dataframe(corridor_df, use_container_width=True, hide_index=True)

    st.download_button(
        label="⬇️ Download Optimal LP Routing Policy (CSV)",
        data=routing_df.to_csv(index=False).encode("utf-8"),
        file_name="clearroute_optimal_routing.csv",
        mime="text/csv",
    )
