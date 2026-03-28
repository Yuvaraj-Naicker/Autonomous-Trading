import pandas as pd
import numpy as np
from market_sim import get_price_data, get_market_context
from strategies import get_signals
from trading_agent import TradingAgent
from critic_agent import CriticAgent
from forensics_agent import diagnose
from self_correct import apply_correction
from risk_manager import RiskManager


def run_single_fold(df_fold, capital, label="FOLD"):
    """Run one backtest fold. Returns performance metrics."""
    strategy_weights = {"MA": 0.33, "RSI": 0.33, "MACD": 0.34}
    corrections_log  = []
    consecutive_fails = 0
    REVIEW_EVERY     = 10

    market_context = get_market_context(df_fold)
    agent = TradingAgent(capital=capital)
    critic = CriticAgent()
    risk  = RiskManager(initial_capital=capital)

    # Regime-aware starting strategy
    regime = market_context.get('regime', 'ranging')
    if regime == 'bear':
        active_strategy = 'MA'
    elif regime == 'ranging':
        active_strategy = 'RSI'
    else:
        active_strategy = 'MACD'
    strategy_weights[active_strategy] += 0.1
    total = sum(strategy_weights.values())
    strategy_weights = {k: round(v/total, 3) for k, v in strategy_weights.items()}

    df_signals   = get_signals(df_fold, active_strategy)
    trade_count  = 0
    last_reviewed = 0
    prev_price   = None

    for i in range(50, len(df_signals)):
        row    = df_signals.iloc[i]
        price  = float(row['Close'].iloc[0]) if hasattr(row['Close'], 'iloc') \
                 else float(row['Close'])
        signal = int(row['signal'].iloc[0]) if hasattr(row['signal'], 'iloc') \
                 else int(row['signal'])

        # Risk check
        safe, reason = risk.check(
            agent.get_portfolio_value(price),
            current_price=price,
            prev_price=prev_price
        )
        if not safe:
            break
        prev_price = price

        trade = agent.execute(price, signal, active_strategy,
                              regime=market_context['regime'])
        if trade:
            risk.record_trade()
            trade_count += 1

        trades_since_last = trade_count - last_reviewed
        if trades_since_last >= REVIEW_EVERY:
            new_trades = agent.trades[last_reviewed:]
            last_reviewed = trade_count
            consecutive_fails += 1

            grade, _anomalies = critic.review(new_trades, capital, active_strategy)
            critic_report = {"grade": grade}

            if critic_report['grade'] in ("FAIL ❌", "HALT"):
                consecutive_fails += 1
            elif critic_report['grade'] == "WARN ⚠️":
                consecutive_fails = max(0, consecutive_fails - 1)
            else:
                consecutive_fails = 0

            if consecutive_fails >= 3:
                break

            if critic_report['grade'] != "PASS ✅":
                diagnosis = diagnose(agent.trades, market_context, critic_report)
                strategy_weights, agent.position_size = apply_correction(
                    diagnosis, strategy_weights, agent.position_size, corrections_log)
                active_strategy = max(strategy_weights, key=strategy_weights.get)
                df_signals = get_signals(df_fold, active_strategy)

    # ── Compute fold metrics ───────────────────────────
    final_price = float(df_fold['Close'].iloc[-1].iloc[0]) \
                  if hasattr(df_fold['Close'].iloc[-1], 'iloc') \
                  else float(df_fold['Close'].iloc[-1])

    start_price = float(df_fold['Close'].iloc[0].iloc[0]) \
                  if hasattr(df_fold['Close'].iloc[0], 'iloc') \
                  else float(df_fold['Close'].iloc[0])

    final_val        = agent.get_portfolio_value(final_price)
    total_return     = round((final_val - capital) / capital * 100, 2)
    bnh_return       = round((final_price - start_price) / start_price * 100, 2)
    alpha            = round(total_return - bnh_return, 2)

    sells = [t for t in agent.trades if t['type'] in ('SELL', 'COVER')]
    wins  = [t for t in sells if t['pnl'] > 0]
    win_rate = round(len(wins) / len(sells) * 100, 1) if sells else 0

    return {
        "label":          label,
        "trades":         trade_count,
        "final_value":    final_val,
        "total_return":   total_return,
        "bnh_return":     bnh_return,
        "alpha":          alpha,
        "win_rate":       win_rate,
        "max_drawdown":   agent.get_drawdown(),
        "corrections":    len(corrections_log),
        "total_fees":     agent.get_total_fees(),
        "regime":         market_context['regime']
    }


def run_walk_forward(symbol="BTC-USD", period="1y", interval="4h",
                     n_splits=4, capital=10000):
    """
    Split 1 year into n_splits folds.
    Each fold: first 75% = train, last 25% = test.
    """
    print("\n" + "=" * 60)
    print("   📊 WALK-FORWARD BACKTEST")
    print(f"   Symbol: {symbol} | Period: {period} | Splits: {n_splits}")
    print("=" * 60)

    df = get_price_data(symbol, period=period, interval=interval)
    total_rows  = len(df)
    fold_size   = total_rows // n_splits
    results     = []

    for fold in range(n_splits):
        start = fold * fold_size
        end   = start + fold_size if fold < n_splits - 1 else total_rows
        df_fold = df.iloc[start:end].copy()

        # Train/test split within fold (75/25)
        split   = int(len(df_fold) * 0.75)
        df_train = df_fold.iloc[:split]
        df_test  = df_fold.iloc[split:]

        label = f"Fold {fold+1} ({df_fold.index[0].date()} → {df_fold.index[-1].date()})"
        print(f"\n🔁 {label}")
        print(f"   Train: {len(df_train)} candles | Test: {len(df_test)} candles")

        # Run on TEST data only (out-of-sample)
        if len(df_test) > 60:
            result = run_single_fold(df_test, capital, label=label)
            results.append(result)

            print(f"   Return: {result['total_return']}% | "
                  f"B&H: {result['bnh_return']}% | "
                  f"Alpha: {result['alpha']}% | "
                  f"WinRate: {result['win_rate']}%")
        else:
            print(f"   ⚠️  Skipped — not enough test data")

    # ── Aggregate Results ──────────────────────────────
    if results:
        avg_return   = round(np.mean([r['total_return']  for r in results]), 2)
        avg_alpha    = round(np.mean([r['alpha']         for r in results]), 2)
        avg_winrate  = round(np.mean([r['win_rate']      for r in results]), 2)
        avg_drawdown = round(np.mean([r['max_drawdown']  for r in results]), 2)
        consistency  = sum(1 for r in results if r['alpha'] > 0)

        print("\n" + "=" * 60)
        print("   📈 WALK-FORWARD SUMMARY")
        print("=" * 60)
        print(f"""
   Folds Tested       : {len(results)}
   Avg Return         : {avg_return}%
   Avg Alpha          : {avg_alpha}%
   Avg Win Rate       : {avg_winrate}%
   Avg Max Drawdown   : {avg_drawdown}%
   Consistent Folds   : {consistency}/{len(results)} beat buy & hold

   {'✅ ROBUST — Agent beats B&H in majority of folds' 
    if consistency > len(results)//2 
    else '⚠️  NEEDS IMPROVEMENT — inconsistent across folds'}
""")

        # Save results
        pd.DataFrame(results).to_csv("walk_forward_results.csv", index=False)
        print("   💾 Results saved → walk_forward_results.csv")

    return results