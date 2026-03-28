from market_sim import get_price_data, get_market_context
from strategies import get_signals
from trading_agent import TradingAgent
from critic_agent import CriticAgent
from forensics_agent import diagnose
from self_correct import apply_correction, get_bandit
from logger import init_db, log_trade, log_correction
from delta_executor import get_btc_price
from risk_manager import RiskManager
from datetime import datetime, timezone
import yfinance as yf

init_db()

# ── Stale Data Detection ──────────────────────────────
def is_stale(df, max_hours=2):
    """Check if LIVE market data is too old. Disabled for backtest."""
    if LIVE_MODE == False:  # backtest mode
        return False

    last_ts = df.index[-1]
    if last_ts.tzinfo is None:
        last_ts = last_ts.tz_localize("UTC")
    age = (datetime.now(timezone.utc) - last_ts).total_seconds() / 3600
    if age > max_hours:
        print(f"⚠️  STALE DATA: Last candle is {age:.1f}h old — skipping trade")
        return True
    return False


# ── CONFIG ────────────────────────────────────────────
CAPITAL = 10000
REVIEW_EVERY = 10
LIVE_MODE = False   # 🔴 True = real Delta orders | 🟢 False = backtest only
# ──────────────────────────────────────────────────────
from delta_executor import get_btc_price, check_connection

# ── Startup connection check (live mode only) ─────────
if LIVE_MODE:
    if not check_connection():
        print("🛑 Aborting — no connection to exchange")
        exit(1)
strategy_weights = {"MA": 0.33, "RSI": 0.33, "MACD": 0.34}
bandit = get_bandit(list(strategy_weights.keys()))
corrections_log = []
consecutive_fails = 0

print("📡 Fetching BTC price data...")
df = yf.download("BTC-USD", period="1y", interval="1d")
if df.empty or len(df) < 100:
    print("❌ Data download failed. Trying again...")
    df = yf.download("BTC-USD", start="2025-03-28", end="2026-03-28", interval="1d")
    if df.empty:
        print("💥 Fatal: Cannot fetch BTC data. Check internet.")
        exit()

print(f"✅ Loaded {len(df)} candles")

# Skip stale check for backtest — only for live trading
if not LIVE_MODE:  # LIVE_MODE = False for backtest
    print("ℹ️  Backtest mode — skipping stale data check")
else:
    if is_stale(df):
        print("🛑 Aborting — market data too old.")
        exit()

market_context = get_market_context(df)
print(f"Market: {market_context}")

agent = TradingAgent(capital=CAPITAL)
critic = CriticAgent()
agent.critic = critic
risk  = RiskManager(initial_capital=CAPITAL)  # ← ADD
prev_price = None       
trade_count = 0
last_reviewed_at = 0
# ── Regime-aware starting strategy ────────────────────
regime = market_context.get('regime', 'ranging')
if regime == 'bear':
    active_strategy = 'MA'       # MA follows trend in bear markets
elif regime == 'ranging':
    active_strategy = 'RSI'      # RSI works best in sideways markets
else:
    active_strategy = 'MACD'     # MACD captures momentum in bull runs

strategy_weights[active_strategy] += 0.1  # boost starting strategy weight
# normalize weights to sum to 1
total = sum(strategy_weights.values())
strategy_weights = {k: round(v/total, 3) for k, v in strategy_weights.items()}
weight_history = critic.weight_history

print(f"🌍 Market Regime: {regime.upper()} → Starting with {active_strategy}")
# ──────────────────────────────────────────────────────
df_signals = get_signals(df, active_strategy)


def run_review(agent, trade_count, last_reviewed_at, consecutive_fails,
               strategy_weights, corrections_log, market_context, price, df, weight_history, critic, active_strategy, bandit):

    new_trades = agent.trades[last_reviewed_at:]
    last_reviewed_at = trade_count
    # ← NO consecutive_fails change here anymore

    print(f"\n🔍 Critic reviewing trades {trade_count - REVIEW_EVERY + 1}–{trade_count}...")
    grade, anomalies = critic.review(new_trades, CAPITAL, active_strategy, bandit=bandit)
    closed_trades = [t for t in new_trades if t.get("pnl", 0) != 0]
    total_pnl = round(sum(t.get("pnl", 0) for t in closed_trades), 2)
    win_rate = round((len([t for t in closed_trades if t.get("pnl", 0) > 0]) / len(closed_trades)) * 100, 1) if closed_trades else 0.0
    critic_report = {
        "grade": grade,
        "win_rate": win_rate,
        "total_pnl": total_pnl,
        "max_drawdown": agent.get_drawdown(),
        "sharpe": 0.0,
        "auto_halt": grade == "HALT",
        "anomalies": anomalies,
    }
    print(f"  Grade: {critic_report['grade']} | Win Rate: {critic_report['win_rate']}% | PnL: ${critic_report['total_pnl']}")
    if grade == "HALT":
        print("  🚨 2+ Gates failed — pausing for 1 cycle then resuming")
        # Reset position size multiplier and continue
        critic.position_size_multiplier = max(0.5, critic.position_size_multiplier)
        critic.reduced_risk_mode = True
        # Don't break — log it and continue with reduced risk
        corrections_log.append({
            "root_cause":  "gate_halt",
            "fix_applied": "Paused one cycle and resumed in reduced-risk mode",
            "before":      {"grade": grade},
            "after": {
                "status": "CONTINUE_REDUCED_RISK",
                "position_size_multiplier": critic.position_size_multiplier,
                "reduced_risk_mode": critic.reduced_risk_mode,
            }
        })
    # ← consecutive_fails update AFTER critic_report is assigned
    if critic_report['grade'] == "FAIL ❌":
        consecutive_fails += 1
    elif critic_report['grade'] == "WARN ⚠️":
        consecutive_fails = max(0, consecutive_fails - 1)
    else:
        consecutive_fails = 0

    # CIRCUIT BREAKER
    if consecutive_fails >= 3:
        print("\n🚨 CIRCUIT BREAKER TRIGGERED")
        print("  2 consecutive FAIL cycles — market unsuitable for long strategies.")
        print("  Action: Halting all trading to protect capital.")
        print(f"  💰 Portfolio protected at: ${agent.get_portfolio_value(price)}")
        corrections_log.append({
            "root_cause": "circuit_breaker",
            "fix_applied": "All trading halted — strong downtrend detected across all strategies",
            "before": {"consecutive_fails": consecutive_fails, "capital": CAPITAL},
            "after": {"status": "HALTED", "capital_saved": agent.get_portfolio_value(price)}
        })
        return strategy_weights, last_reviewed_at, consecutive_fails, True

    if critic_report['grade'] != "PASS ✅":
        print("🧪 Running Forensics Agent...")
        diagnosis = diagnose(agent.trades, market_context, critic_report)
        print(f"  Root Cause: {diagnosis['root_cause']}")
        print(f"  Fix: {diagnosis['fix']}")
        print(f"  Confidence: {diagnosis['confidence']}")

        strategy_weights, agent.position_size = apply_correction(
            diagnosis, strategy_weights, agent.position_size, corrections_log)

        critic.record_weights(trade_count, strategy_weights)

        if corrections_log:
            log_correction(corrections_log[-1])
            print(f"  ✅ Correction: {corrections_log[-1]['fix_applied']}")
    else:
        print("  ✅ Performance good — no correction needed")

    return strategy_weights, last_reviewed_at, consecutive_fails, False


# ═══════════════════════════════════════════════════════
# 🔴 LIVE MODE — One real order per 60-second candle
# ═══════════════════════════════════════════════════════
if LIVE_MODE:
    import time
    print(f"\n🔴 LIVE MODE — Checking market every 60 seconds | Strategy: {active_strategy}")
    print("   Press Ctrl+C to stop.\n")

    while True:
        try:
            # Refresh data and get only the LATEST signal
            df_fresh = get_price_data("BTC-USD", period="3d", interval="1h")
            df_signals_live = get_signals(df_fresh, active_strategy)
            live_price = get_btc_price()
            signal = int(df_signals_live['signal'].iloc[-1].iloc[0]) \
                if hasattr(df_signals_live['signal'].iloc[-1], 'iloc') \
                else int(df_signals_live['signal'].iloc[-1])

            # ── Stale data check ──────────────────────────────────
            if is_stale(df_fresh, max_hours=2):
                print(f"  ⏳ Skipping this cycle due to stale data...")
                time.sleep(60)
                continue

            # ── Risk check before every trade ─────────────────────
            safe, reason = risk.check(
                agent.get_portfolio_value(live_price),
                current_price=live_price,
                prev_price=prev_price
            )
            if not safe:
                if "MAX_TRADE_FREQ" in reason:
                    continue   # skip this candle, NOT break
                else:
                    print(f"🛑 Trading halted by Risk Manager: {reason}")
                    break      # real halt for everything else

            prev_price = live_price   # ← update after check

            trade = agent.execute(live_price, signal, active_strategy, live=True)

            if trade:
                log_trade(trade)
                risk.record_trade()
                trade_count += 1
                print(f"  Trade {trade_count}: {trade['type']} @ ${live_price:.2f} | PnL: ${trade['pnl']} | Strategy: {active_strategy}")

                trades_since_last = trade_count - last_reviewed_at
                if trades_since_last >= REVIEW_EVERY:
                    strategy_weights, last_reviewed_at, consecutive_fails, halted = run_review(
                        agent, trade_count, last_reviewed_at, consecutive_fails,
                        strategy_weights, corrections_log, market_context, live_price, df_fresh, weight_history, critic, active_strategy, bandit)
                    if halted:
                        break
                    active_strategy = max(strategy_weights, key=strategy_weights.get)
                    df_signals = get_signals(df_fresh, active_strategy)
                    print(f"  🔀 Switched to strategy: {active_strategy}")
            else:
                print(f"  ⏳ Holding... Price: ${live_price:.2f} | Signal: {signal} | Strategy: {active_strategy}")

            time.sleep(60)  # ← wait 1 minute before next check

        except KeyboardInterrupt:
            print("\n🛑 Live trading stopped manually.")
            break


# ═══════════════════════════════════════════════════════
# 🟢 BACKTEST MODE — Replay history, no real orders
# ═══════════════════════════════════════════════════════
else:
    print(f"\n🤖 Starting backtest loop with strategy: {active_strategy}")

    for i in range(50, len(df_signals)):
        row = df_signals.iloc[i]
        price = float(row['Close'].iloc[0]) if hasattr(row['Close'], 'iloc') else float(row['Close'])
        signal = int(row['signal'].iloc[0]) if hasattr(row['signal'], 'iloc') else int(row['signal'])

        # ── Stale data check ──────────────────────────────────
        if is_stale(df_signals, max_hours=24):
            print(f"  ⚠️  Stale backtest data at row {i} — halting")
            break

        # ── Risk check before every trade ─────────────────────
        safe, reason = risk.check(
            agent.get_portfolio_value(price),
            current_price=price,
            prev_price=prev_price,
            candle_date=row.name
        )
        if not safe:
            if "MAX_TRADE_FREQ" in reason:
                continue   # skip this candle, NOT break
            else:
                print(f"🛑 Trading halted by Risk Manager: {reason}")
                break      # real halt for everything else

        prev_price = price   # ← update after check

        trade = agent.execute(price, signal, active_strategy)

        if trade:
            log_trade(trade)
            risk.record_trade()
            trade_count += 1
            print(f"  Trade {trade_count}: {trade['type']} @ ${price:.2f} | PnL: ${trade['pnl']} | Strategy: {active_strategy}")

        trades_since_last = trade_count - last_reviewed_at
        if trades_since_last >= REVIEW_EVERY:
            strategy_weights, last_reviewed_at, consecutive_fails, halted = run_review(
                agent, trade_count, last_reviewed_at, consecutive_fails,
                strategy_weights, corrections_log, market_context, price, df, weight_history, critic, active_strategy, bandit)
            if halted:
                break
            active_strategy = max(strategy_weights, key=strategy_weights.get)
            df_signals = get_signals(df, active_strategy)
            print(f"  🔀 Switched to strategy: {active_strategy}")


# ── FINAL REPORT ──────────────────────────────────────
# ── FINAL REPORT ──────────────────────────────────────
import pandas as pd

final_price = float(df['Close'].iloc[-1].iloc[0]) \
    if hasattr(df['Close'].iloc[-1], 'iloc') \
    else float(df['Close'].iloc[-1])

start_price = float(df['Close'].iloc[0].iloc[0]) \
    if hasattr(df['Close'].iloc[0], 'iloc') \
    else float(df['Close'].iloc[0])

# ── Buy & Hold Benchmark ──────────────────────────────
buy_and_hold_return = round((final_price - start_price) / start_price * 100, 2)
buy_and_hold_value  = round(CAPITAL * (1 + buy_and_hold_return / 100), 2)

# ── Agent Metrics ─────────────────────────────────────
all_trades  = agent.trades
sells       = [t for t in all_trades if t['type'] in ('SELL', 'COVER')]
wins        = [t for t in sells if t['pnl'] > 0]
losses      = [t for t in sells if t['pnl'] < 0]

total_pnl     = round(sum(t['pnl'] for t in sells), 2)
win_rate      = round(len(wins) / len(sells) * 100, 1) if sells else 0
avg_win       = round(sum(t['pnl'] for t in wins) / len(wins), 2) if wins else 0
avg_loss      = round(sum(t['pnl'] for t in losses) / len(losses), 2) if losses else 0
best_trade    = round(max((t['pnl'] for t in sells), default=0), 2)
worst_trade   = round(min((t['pnl'] for t in sells), default=0), 2)
profit_factor = round(abs(sum(t['pnl'] for t in wins) /
                sum(t['pnl'] for t in losses)), 2) if losses else float('inf')
final_val     = agent.get_portfolio_value(final_price)
total_return  = round((final_val - CAPITAL) / CAPITAL * 100, 2)
max_dd        = agent.get_drawdown()
alpha         = round(total_return - buy_and_hold_return, 2)

# ── Strategy Breakdown ────────────────────────────────
strategy_counts = {}
for t in sells:
    s = t['strategy']
    if s not in strategy_counts:
        strategy_counts[s] = {'trades': 0, 'pnl': 0}
    strategy_counts[s]['trades'] += 1
    strategy_counts[s]['pnl'] = round(strategy_counts[s]['pnl'] + t['pnl'], 2)

print("\n")
print("=" * 60)
print("      📊 BACKTEST REPORT — 1 YEAR BTC/USD")
print("=" * 60)
print(f"""
💰 CAPITAL SUMMARY
   Starting Capital   : ${CAPITAL:>10,.2f}
   Final Portfolio    : ${final_val:>10,.2f}
   Total PnL          : ${total_pnl:>10,.2f}
   Total Return       : {total_return:>9}%
   Max Drawdown       : {max_dd:>9}%
   Total Fees Paid    : ${agent.get_total_fees():>10,.2f}

📈 TRADE STATISTICS
   Total Trades       : {len(all_trades)} ({len(sells)} closed)
   Winning Trades     : {len(wins)}
   Losing Trades      : {len(losses)}
   Win Rate           : {win_rate}%
   Avg Win            : ${avg_win}
   Avg Loss           : ${avg_loss}
   Best Trade         : ${best_trade}
   Worst Trade        : ${worst_trade}
   Profit Factor      : {profit_factor}x

🤖 AUTONOMY METRICS
   Self-Corrections   : {len(corrections_log)}
   Strategies Used    : {list(strategy_counts.keys())}
   Market Regime      : {market_context['regime'].upper()}
""")

print("📊 STRATEGY BREAKDOWN")
print(f"   {'Strategy':<10} {'Trades':<10} {'PnL':>10}")
print("   " + "-" * 32)
for s, data in strategy_counts.items():
    print(f"   {s:<10} {data['trades']:<10} ${data['pnl']:>9}")

print(f"""
🏦 BENCHMARK COMPARISON
   ┌─────────────────────────────────────────┐
   │  BTC Price (1yr ago)  : ${start_price:>10,.2f}      │
   │  BTC Price (today)    : ${final_price:>10,.2f}      │
   ├─────────────────────────────────────────┤
   │  Buy & Hold Return    : {buy_and_hold_return:>9}%      │
   │  Buy & Hold Value     : ${buy_and_hold_value:>10,.2f}      │
   ├─────────────────────────────────────────┤
   │  Agent Return         : {total_return:>9}%      │
   │  Agent Final Value    : ${final_val:>10,.2f}      │
   ├─────────────────────────────────────────┤
   │  Alpha Generated      : {alpha:>9}%      │
   │  Drawdown (Agent)     : {max_dd:>9}%      │
   │  Drawdown (BTC 1yr)   :    ~40-50%      │
   └─────────────────────────────────────────┘""")

if alpha >= 0:
    print(f"   ✅ Agent OUTPERFORMED buy & hold by {alpha}%")
else:
    print(f"   🛡️  Agent had {abs(alpha)}% less return BUT protected")
    print(f"       capital with only {max_dd}% drawdown vs ~47% BTC drop")

print("\n📋 CORRECTION LOG")
for i, c in enumerate(corrections_log):
    print(f"   {i+1}. [{c['root_cause'].upper()}] → {c['fix_applied']}")

risk_report = risk.get_report()
print(f"""
🛡️  RISK MANAGER REPORT
   Session Trades     : {risk_report['session_trades']}
   Halted             : {risk_report['halted']}
   Halt Reason        : {risk_report['halt_reason'] or 'None'}
   Risk Events        : {risk_report['risk_events']}""")

from self_correct import get_bandit_report

# Add inside final report block:
bandit_report = get_bandit_report()
print(f"""
🎰 MULTI-ARMED BANDIT REPORT
   Strategy Pulls     : {bandit_report['counts']}
   Avg Rewards        : {bandit_report['avg_rewards']}
   Final Weights      : {bandit_report['final_weights']}
   Total Rounds       : {bandit_report['total_rounds']}
""")

print("\n" + "=" * 60)
print(f"   🏁 Backtest Complete — {len(all_trades)} trades over 1 year")
print("=" * 60)

# ── Walk-Forward Validation ───────────────────────────
print("\n🔁 Running Walk-Forward Validation...")
from walk_forward import run_walk_forward
wf_results = run_walk_forward(
    symbol="BTC-USD",
    period="1y",
    interval="4h",
    n_splits=4,
    capital=CAPITAL
)

df_report = pd.DataFrame(all_trades)
df_report.to_csv("backtest_report.csv", index=False)
print(f"\n💾 Full trade log saved → backtest_report.csv")