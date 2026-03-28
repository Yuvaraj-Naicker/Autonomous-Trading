import time
from datetime import datetime, date


# ── Risk Parameters ────────────────────────────────────
DAILY_LOSS_CAP      = 0.10   # halt if down 10% in one day
MAX_POSITION_RISK   = 0.10   # max 10% of capital in one trade
MAX_TRADES_PER_DAY  = 20     # max trades per calendar day
MAX_TRADE_FREQUENCY = 200    # max trades per full backtest session
VOLATILITY_HALT_PCT = 8.0    # halt if BTC moves 8% in one candle


class RiskManager:
    def __init__(self, initial_capital):
        self.initial_capital = initial_capital
        self.session_start   = initial_capital
        self.session_date    = None   # ← tracks BACKTEST date, not real date
        self.daily_trades    = 0      # ← resets each backtest day
        self.trade_count     = 0      # ← total session trades (never resets)
        self.halted          = False
        self.halt_reason     = None
        self.risk_log        = []

    # ── Daily Reset — uses BACKTEST date ──────────────
    def reset_daily(self, current_portfolio, candle_date=None):
        """
        Reset daily counters when the backtest date changes.
        candle_date: datetime/date from the backtest candle (not real today)
        """
        today = candle_date if candle_date else date.today()

        # Convert to date if datetime passed
        if hasattr(today, 'date'):
            today = today.date()

        if today != self.session_date:
            self.session_date  = today
            self.session_start = current_portfolio  # reset daily baseline
            self.daily_trades  = 0                  # ← KEY FIX: reset per backtest day
            print(f"  📅 New day [{today}] | Portfolio: ${current_portfolio:,.2f} | Daily trades reset")

    # ── Main Risk Check ───────────────────────────────
    def check(self, current_portfolio, current_price=None,
              prev_price=None, candle_date=None):
        """
        Run all risk gates. Returns (safe, reason).
        safe=True  → continue trading
        safe=False → halt immediately

        Pass candle_date from backtest loop for correct daily resets.
        """
        if self.halted:
            return False, self.halt_reason

        # Reset daily counters if new backtest day
        self.reset_daily(current_portfolio, candle_date)

        # ── Gate 1: Daily Loss Cap ─────────────────────
        daily_loss_pct = (self.session_start - current_portfolio) / self.session_start * 100
        if daily_loss_pct >= DAILY_LOSS_CAP * 100:
            return self._halt(
                f"DAILY_LOSS_CAP: Lost {daily_loss_pct:.2f}% today "
                f"(limit: {DAILY_LOSS_CAP * 100:.0f}%)"
            )

        # ── Gate 2: Daily Trade Count ──────────────────
        if self.daily_trades >= MAX_TRADES_PER_DAY:
            # Don't halt entire session — just skip today
            return False, f"MAX_TRADE_FREQ: Exceeded {MAX_TRADES_PER_DAY} trades today — wait for next day"

        # ── Gate 3: Session Total Cap ──────────────────
        if self.trade_count >= MAX_TRADE_FREQUENCY:
            return self._halt(
                f"MAX_FREQUENCY: {self.trade_count} total trades hit session limit of {MAX_TRADE_FREQUENCY}"
            )

        # ── Gate 4: Volatility Spike ───────────────────
        if current_price and prev_price and prev_price > 0:
            candle_move = abs(current_price - prev_price) / prev_price * 100
            if candle_move >= VOLATILITY_HALT_PCT:
                return self._halt(
                    f"VOLATILITY_SPIKE: {candle_move:.2f}% move detected "
                    f"(limit: {VOLATILITY_HALT_PCT}%)"
                )

        # ── Gate 5: Capital Wipeout Protection ─────────
        if current_portfolio < self.initial_capital * 0.85:
            return self._halt(
                f"CAPITAL_PROTECTION: Portfolio below 85% of initial "
                f"(${current_portfolio:,.2f})"
            )

        return True, "OK"

    # ── Record Trade ───────────────────────────────────
    def record_trade(self):
        self.trade_count  += 1
        self.daily_trades += 1   # ← track both session + daily

    # ── Halt ───────────────────────────────────────────
    def _halt(self, reason):
        self.halted      = True
        self.halt_reason = reason
        self.risk_log.append({
            "time":   datetime.now().strftime("%H:%M:%S"),
            "reason": reason
        })
        print(f"\n🚨 RISK MANAGER HALT: {reason}")
        return False, reason

    # ── Report ─────────────────────────────────────────
    def get_report(self):
        return {
            "session_trades": self.trade_count,
            "halted":         self.halted,
            "halt_reason":    self.halt_reason,
            "risk_events":    len(self.risk_log),
            "risk_log":       self.risk_log
        }