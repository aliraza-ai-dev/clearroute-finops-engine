# ClearRoute FinOps Engine
**Automated Payment Gateway Routing Optimization & Real-Time Settlement Leakage Forensics**

ClearRoute FinOps is an end-to-end financial analytics and decision-optimization engine designed to detect silent payment processor degradations in real time and dynamically reallocate transaction routing to minimize processing costs while enforcing strict authorization SLA guarantees.

---

## Key Capabilities & Mathematical Architecture

1. **Sequential Outage Forensics (`src/sprt_detector.py`):**
   * Implements **Wald's Sequential Probability Ratio Test (SPRT)** with **Page's CUSUM reflecting barriers** over Bernoulli authorization streams.
   * Detects a silent Day 18 degradation on `Checkout.com × Visa` (`93.4% → 85.4%` approval drop) within **17 transactions** (`~27 minutes`), avoiding full-day batch reporting delays.

2. **Constrained Linear Programming Router (`src/routing_optimizer.py`):**
   * Formulates multi-gateway traffic allocation as a linear optimization problem solved via **SciPy HiGHS (`linprog`)**.
   * Minimizes blended processing and cross-border FX basis-point (`bps`) fees subject to minimum approval-rate SLAs (`>= 93.5%`), per-gateway concentration caps, and traffic conservation ($\sum w_i = 1$).

3. **Executive Settlement Leakage Waterfall (`src/leakage_bridge.py`):**
   * Decomposes **$21.67M** in gross attempted payment volume across baseline authorization declines, Day 18+ outage excess losses, base gateway fees, and cross-border FX spreads—quantifying **$92,165/month ($1.11M annualized)** in recoverable FinOps lift.

4. **Interactive FinOps Command Center (`app/dashboard.py`):**
   * Built with **Streamlit** and **Plotly**, featuring 1-click routing policy presets, live SLA/capacity constraint sliders, interactive corridor SPRT inspection, approval heatmaps, and downloadable optimal routing policies.

---

## Project Structure

```text
clearroute-finops-engine/
├── app/
│   └── dashboard.py           # Interactive Streamlit & Plotly Command Center
├── src/
│   ├── data_generator.py      # Calibrated 250K-row settlement log simulator
│   ├── ingestion.py           # Schema validation, gateway scorecards & bps matrices
│   ├── sprt_detector.py       # Real-time Wald CUSUM-SPRT anomaly detector
│   ├── routing_optimizer.py   # SciPy constrained linear programming allocator
│   └── leakage_bridge.py      # CFO settlement waterfall & recovery attribution
├── tests/
│   └── test_engines.py        # Automated mathematical & constraint unit tests
├── requirements.txt
└── README.md
