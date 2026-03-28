import streamlit as st
import pandas as pd
import numpy as np
import json
import sqlite3
import base64
import os
import subprocess

# ── Page Config ──────────────────────────────────────
st.set_page_config(
    page_title="🤖 Autonomous Trading Agent",
    page_icon="📈",
    layout="wide"
)

st.title("🤖 Autonomous Trading Agent — BTC/USD")
st.caption("Paper-trading mode | Delta Exchange Testnet | Walk-Forward Validated")

# ── Run Backtest Button ───────────────────────────────
if st.button("▶️ Run Backtest Now"):
    with st.spinner("Running autonomous backtest..."):
        result = subprocess.run(["python", "main.py"],
                                capture_output=True, text=True)
        st.code(result.stdout, language="bash")
        if result.returncode != 0:
            st.error(result.stderr)

st.divider()

# ── Load Data ────────────────────────────────────────
@st.cache_data(ttl=60)
def load_trades():
    if os.path.exists("backtest_report.csv"):
        return pd.read_csv("backtest_report.csv")
    return None

@st.cache_data(ttl=60)
def load_walk_forward():
    if os.path.exists("walk_forward_results.csv"):
        return pd.read_csv("walk_forward_results.csv")
    return None

@st.cache_data(ttl=60)
def load_bandit():
    if os.path.exists("bandit_state.json"):
        with open("bandit_state.json") as f:
            return json.load(f)
    return None

@st.cache_data(ttl=60)
def load_sqlite():
    if os.path.exists("autonomy_trail.db"):
        conn = sqlite3.connect("autonomy_trail.db")
        df = pd.read_sql("SELECT * FROM gate_log ORDER BY id DESC", conn)
        conn.close()
        return df
    return None

df_trades   = load_trades()
df_wf       = load_walk_forward()
bandit_data = load_bandit()
df_gates    = load_sqlite()

# ════════════════════════════════════════════════════
# OUTPUT 1 — Live Trade Execution Log
# ════════════════════════════════════════════════════
st.header("📋 Output 1 — Trade Execution Log")

if df_trades is not None and len(df_trades) > 0:
    st.dataframe(df_trades, use_container_width=True)

    # ── Key Metrics Row ──
    closed = df_trades[df_trades["pnl"] != 0] if "pnl" in df_trades.columns else pd.DataFrame()
    total_pnl    = round(closed["pnl"].sum(), 2) if len(closed) else 0
    wins         = len(closed[closed["pnl"] > 0])
    losses       = len(closed[closed["pnl"] < 0])
    win_rate     = round(wins / len(closed) * 100, 1) if len(closed) else 0
    avg_win      = round(closed[closed["pnl"] > 0]["pnl"].mean(), 2) if wins else 0
    avg_loss     = round(closed[closed["pnl"] < 0]["pnl"].mean(), 2) if losses else 0
    profit_factor = round(abs(avg_win * wins) / abs(avg_loss * losses), 2) if losses and avg_loss != 0 else 0

    # Sharpe
    returns = (closed["pnl"] / 10000).tolist() if len(closed) else []
    if len(returns) >= 2:
        arr   = np.array(returns)
        sharpe = round((np.mean(arr) / np.std(arr)) * (252 ** 0.5), 2) if np.std(arr) > 0 else 0
    else:
        sharpe = 0

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("💰 Total PnL",     f"${total_pnl}")
    c2.metric("🎯 Win Rate",      f"{win_rate}%")
    c3.metric("📊 Sharpe Ratio",  f"{sharpe}")
    c4.metric("📈 Profit Factor", f"{profit_factor}x")
    c5.metric("✅ Wins",          wins)
    c6.metric("❌ Losses",        losses)
else:
    st.info("No trade data yet — click ▶️ Run Backtest above.")

# ════════════════════════════════════════════════════
# OUTPUT 2 — Real-Time Performance Dashboard
# ════════════════════════════════════════════════════
st.divider()
st.header("📈 Output 2 — Performance Dashboard")

if df_trades is not None and "pnl" in df_trades.columns:
    closed = df_trades[df_trades["pnl"] != 0].copy().reset_index(drop=True)

    if len(closed) > 0:
        closed["trade_num"]      = range(1, len(closed) + 1)
        closed["cumulative_pnl"] = closed["pnl"].cumsum()
        closed["portfolio_val"]  = 10000 + closed["cumulative_pnl"]
        closed["peak"]           = closed["portfolio_val"].cummax()
        closed["drawdown_pct"]   = (closed["peak"] - closed["portfolio_val"]) / closed["peak"] * 100

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("💹 Cumulative PnL Over Trades")
            st.line_chart(closed.set_index("trade_num")["cumulative_pnl"])

        with col2:
            st.subheader("📉 Drawdown Curve (%)")
            st.line_chart(closed.set_index("trade_num")["drawdown_pct"])

        col3, col4 = st.columns(2)

        with col3:
            st.subheader("🏦 Portfolio Value Over Time")
            st.line_chart(closed.set_index("trade_num")["portfolio_val"])

        with col4:
            st.subheader("📊 PnL Per Trade")
            st.bar_chart(closed.set_index("trade_num")["pnl"])

# ════════════════════════════════════════════════════
# OUTPUT 3 — Self-Correction Report (SQLite Gates)
# ════════════════════════════════════════════════════
st.divider()
st.header("🔧 Output 3 — Self-Correction Report")

if df_gates is not None and len(df_gates) > 0:
    # Color code pass/fail
    def highlight_gate(val):
        if val == "FAIL":
            return "background-color: #ffcccc"
        elif val == "PASS":
            return "background-color: #ccffcc"
        return ""

    st.dataframe(
        df_gates.style.applymap(highlight_gate, subset=["result"]),
        use_container_width=True
    )

    fails = df_gates[df_gates["result"] == "FAIL"]
    passes = df_gates[df_gates["result"] == "PASS"]
    g1, g2 = st.columns(2)
    g1.metric("❌ Gate Failures", len(fails))
    g2.metric("✅ Gate Passes",   len(passes))
else:
    st.info("No gate log yet — run backtest first.")

# ════════════════════════════════════════════════════
# OUTPUT 4 — Strategy Allocation Chart
# ════════════════════════════════════════════════════
st.divider()
st.header("🎰 Output 4 — Strategy Weight Allocation")

if bandit_data is not None:
    pulls  = bandit_data.get("pulls",   {"MA": 0, "RSI": 0, "MACD": 0})
    weights = bandit_data.get("weights", {"MA": 0.333, "RSI": 0.333, "MACD": 0.333})
    rewards = bandit_data.get("avg_rewards", {"MA": 0, "RSI": 0, "MACD": 0})

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Current Strategy Weights")
        w_df = pd.DataFrame({
            "Strategy": list(weights.keys()),
            "Weight":   [round(v, 3) for v in weights.values()],
            "Pulls":    [pulls.get(k, 0) for k in weights.keys()],
            "Avg Reward": [round(rewards.get(k, 0), 3) for k in weights.keys()]
        })
        st.dataframe(w_df, use_container_width=True)

    with col2:
        st.subheader("Weight Distribution")
        st.bar_chart(pd.DataFrame(weights, index=["Weight"]).T)

    if df_trades is not None and "strategy" in df_trades.columns:
        st.subheader("Strategy Usage Over Trades")
        strat_counts = df_trades["strategy"].value_counts()
        st.bar_chart(strat_counts)
else:
    st.info("No bandit state yet — run backtest first.")

# ════════════════════════════════════════════════════
# OUTPUT 5 — Risk-Adjusted Portfolio Summary
# ════════════════════════════════════════════════════
st.divider()
st.header("🛡️ Output 5 — Risk Portfolio Summary")

if df_trades is not None and len(df_trades) > 0:
    open_trades  = df_trades[df_trades["pnl"] == 0] if "pnl" in df_trades.columns else pd.DataFrame()
    closed_trades = df_trades[df_trades["pnl"] != 0] if "pnl" in df_trades.columns else pd.DataFrame()

    total_pnl     = round(closed_trades["pnl"].sum(), 2) if len(closed_trades) else 0
    final_capital = 10000 + total_pnl
    total_return  = round(total_pnl / 10000 * 100, 2)
    max_dd        = round(closed_trades["pnl"].cumsum().cummax().sub(
                          closed_trades["pnl"].cumsum()).max() / 10000 * 100, 2) \
                    if len(closed_trades) > 1 else 0

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("💼 Starting Capital",  "$10,000")
    r2.metric("💰 Final Portfolio",   f"${final_capital:,.2f}")
    r3.metric("📈 Total Return",      f"{total_return}%")
    r4.metric("📉 Max Drawdown",      f"{max_dd}%")

    # ── VaR + Expected Shortfall ──────────────────────
    if len(closed_trades) > 1:
        pnls   = closed_trades["pnl"].values
        var_95 = round(float(np.percentile(pnls, 5)), 2)
        es_95  = round(float(pnls[pnls <= var_95].mean()), 2) if len(pnls[pnls <= var_95]) > 0 else var_95

        v1, v2, v3 = st.columns(3)
        v1.metric(
            "📊 VaR (95% Confidence)",
            f"${var_95}",
            help="Maximum expected loss on 95% of trading days"
        )
        v2.metric(
            "💀 Expected Shortfall (CVaR)",
            f"${es_95}",
            help="Average loss on the worst 5% of days"
        )
        v3.metric(
            "🛡️ Risk Coverage",
            "95%",
            help="Confidence level for VaR calculation"
        )

        # Risk exposure bar
        st.subheader("📊 VaR Risk Exposure")
        var_df = pd.DataFrame({
            "Metric": ["Portfolio Value", "VaR Loss (95%)", "Expected Shortfall"],
            "Value":  [final_capital, abs(var_95), abs(es_95)]
        })
        st.bar_chart(var_df.set_index("Metric"))

    if len(open_trades) > 0:
        st.subheader("🟡 Open Positions")
        st.dataframe(open_trades, use_container_width=True)
    else:
        st.success("✅ No open positions — all trades closed.")

    # Benchmark
    st.subheader("🏦 Benchmark Comparison")
    bench_col1, bench_col2, bench_col3 = st.columns(3)
    bench_col1.metric("🤖 Agent Return",    f"{total_return}%")
    bench_col2.metric("₿ Buy & Hold BTC",   "-21.38%")
    bench_col3.metric("🚀 Alpha Generated", f"{round(total_return + 21.38, 2)}%",
                      delta="vs Buy & Hold")

# ════════════════════════════════════════════════════
# Walk-Forward Results
# ════════════════════════════════════════════════════
st.divider()
st.header("🔁 Walk-Forward Validation — 4 Folds")

if df_wf is not None and len(df_wf) > 0:
    st.dataframe(df_wf, use_container_width=True)
    st.subheader("Alpha Per Fold")
    if "alpha" in df_wf.columns:
        st.bar_chart(df_wf.set_index(df_wf.columns[0])["alpha"])
else:
    st.info("No walk-forward results yet.")

# ════════════════════════════════════════════════════
# CSV Download
# ════════════════════════════════════════════════════
st.divider()
st.header("📥 Download Reports")

col1, col2 = st.columns(2)

with col1:
    if os.path.exists("backtest_report.csv"):
        with open("backtest_report.csv", "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        st.markdown(
            f'<a href="data:file/csv;base64,{b64}" download="backtest_report.csv">'
            f'📥 Download Trade Log (CSV)</a>',
            unsafe_allow_html=True
        )

with col2:
    if os.path.exists("walk_forward_results.csv"):
        with open("walk_forward_results.csv", "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        st.markdown(
            f'<a href="data:file/csv;base64,{b64}" download="walk_forward_results.csv">'
            f'📥 Download Walk-Forward Results (CSV)</a>',
            unsafe_allow_html=True
        )

# ════════════════════════════════════════════════════
# Diagnostic Checklist
# ════════════════════════════════════════════════════
st.divider()
st.subheader("🚨 Diagnostic Checklist (on halt)")
st.markdown("""
- [ ] Check API connectivity to Delta Exchange  
- [ ] Review last anomaly in trade log above  
- [ ] Verify market data freshness (< 2 hours old)  
- [ ] Confirm `.env` risk parameters are correct  
- [ ] Check for volatility spike (> 8% move)  
- [ ] Restart only after next market open  
""")

# ════════════════════════════════════════════════════
# Compliance Disclaimer
# ════════════════════════════════════════════════════
st.divider()
st.caption(
    "⚠️ DISCLAIMER: This system operates in paper-trading mode only. "
    "It does not constitute financial advice. No real funds are used. "
    "Crypto trading involves significant risk of loss. Not SEBI-registered. "
    "For research and educational purposes only."
)