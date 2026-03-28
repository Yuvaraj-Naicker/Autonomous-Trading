import os
from dotenv import load_dotenv
from delta_executor import place_order, get_btc_price

load_dotenv()

# ── Fee & Slippage Model ───────────────────────────────
TAKER_FEE   = 0.0005   # 0.05% Delta Exchange taker fee
SLIPPAGE    = 0.0003   # 0.03% estimated slippage per trade
TOTAL_COST  = TAKER_FEE + SLIPPAGE  # 0.08% per trade


class TradingAgent:
    def __init__(self, capital=10000, position_size=0.1, critic=None):
        self.initial_capital = capital
        self.capital = capital
        self.position = 0
        self.position_size = position_size
        self.position_size_multiplier = 1.0
        self.short_position = 0
        self.short_entry = 0
        self.trades = []
        self.equity_curve = [capital]
        self.total_fees_paid = 0  # ← track fees separately
        self.critic = critic
        self.win_rate = 0.5
        self.avg_win = 1
        self.avg_loss = -1

    def _update_trade_stats(self):
        closed = [t for t in self.trades if t['type'] in ('SELL', 'COVER')]
        if not closed:
            self.win_rate = 0.5
            self.avg_win = 1
            self.avg_loss = -1
            return

        pnls = [t['pnl'] for t in closed]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p < 0]
        self.win_rate = len(wins) / len(pnls) if pnls else 0.5
        self.avg_win = (sum(wins) / len(wins)) if wins else 1
        self.avg_loss = (sum(losses) / len(losses)) if losses else -1

    def close_trade(self, price, trade_type, pnl=0.0, release_amount=0.0):
        # Release reserved capital first, then compound realised PnL.
        self.capital += release_amount
        self.capital += pnl
        if self.critic is not None:
            self.position_size_multiplier = getattr(self.critic, 'position_size_multiplier', 1.0)

    def calculate_position_size(self, price, volatility_pct):
        # Kelly Criterion capped at 0.25x
        win_rate = self.win_rate if self.win_rate > 0 else 0.5
        avg_win = self.avg_win if self.avg_win > 0 else 1
        avg_loss = abs(self.avg_loss) if self.avg_loss != 0 else 1
        kelly = win_rate - (1 - win_rate) / (avg_win / avg_loss)
        kelly = max(0.05, min(kelly, 0.25))  # floor at 5%, cap at 25%

        # Volatility scaling — reduce size in high vol
        vol_scalar = 1.0 / (1 + volatility_pct / 10)

        critic_multiplier = self.position_size_multiplier
        if self.critic is not None:
            critic_multiplier = getattr(self.critic, 'position_size_multiplier', 1.0)
            self.position_size_multiplier = critic_multiplier

        base_size = self.capital * 0.25 # 10% base
        final_size = base_size * kelly * vol_scalar * critic_multiplier
        return round(final_size / price, 6) if price > 0 else 0

    def execute(self, price, signal, strategy_name, live=False, regime='ranging', volatility_pct=0.0):
        trade = None
        self._update_trade_stats()

        # Block longs in bear, block shorts in bull
        if regime == 'bear' and signal == 1 and self.short_position == 0:
            signal = 0
        if regime == 'bull' and signal == -1 and self.position == 0:
            signal = 0

        # ── LONG BUY ──────────────────────────────────
        if signal == 1 and self.position == 0 and self.short_position == 0:
            live_price = get_btc_price() if live else price
            if live_price is None:
                return None

            size_units = self.calculate_position_size(live_price, volatility_pct)
            amount = size_units * live_price
            if amount <= 0:
                return None

            if live:
                place_order('buy', size=1)

            fee = amount * TOTAL_COST
            self.total_fees_paid += fee
            effective_amount = amount - fee          # ← deduct fee
            self.position = effective_amount / live_price
            self.capital -= amount
            trade = {
                "type": "BUY",
                "price": round(live_price, 2),
                "strategy": strategy_name,
                "pnl": 0,
                "fee": round(fee, 4),
                "capital_after": round(self.capital, 2)
            }

        # ── LONG SELL ─────────────────────────────────
        elif signal == -1 and self.position > 0:
            live_price = get_btc_price() if live else price
            if live_price is None:
                return None
            if live:
                place_order('sell', size=1)

            proceeds = self.position * live_price
            fee = proceeds * TOTAL_COST
            self.total_fees_paid += fee
            net_proceeds = proceeds - fee            # ← deduct fee
            pnl = net_proceeds - (self.position * self.get_avg_buy_price())
            release_amount = self.position * self.get_avg_buy_price()
            self.close_trade(live_price, "SELL", pnl=pnl, release_amount=release_amount)
            self.position = 0
            trade = {
                "type": "SELL",
                "price": round(live_price, 2),
                "strategy": strategy_name,
                "pnl": round(pnl, 2),
                "fee": round(fee, 4),
                "capital_after": round(self.capital, 2)
            }

        # ── SHORT SELL ────────────────────────────────
        elif signal == -1 and self.position == 0 and self.short_position == 0:
            live_price = get_btc_price() if live else price
            if live_price is None:
                return None

            size_units = self.calculate_position_size(live_price, volatility_pct)
            amount = size_units * live_price
            if amount <= 0:
                return None

            if live:
                place_order('sell', size=1)

            fee = amount * TOTAL_COST
            self.total_fees_paid += fee
            self.short_position = (amount - fee) / live_price
            self.short_entry = live_price
            self.capital -= amount
            trade = {
                "type": "SHORT",
                "price": round(live_price, 2),
                "strategy": strategy_name,
                "pnl": 0,
                "fee": round(fee, 4),
                "capital_after": round(self.capital, 2)
            }

        # ── SHORT COVER ───────────────────────────────
        elif signal == 1 and self.position == 0 and self.short_position > 0:
            live_price = get_btc_price() if live else price
            if live_price is None:
                return None
            if live:
                place_order('buy', size=1)

            gross_pnl = (self.short_entry - live_price) * self.short_position
            cover_value = self.short_position * live_price
            fee = cover_value * TOTAL_COST
            self.total_fees_paid += fee
            net_pnl = gross_pnl - fee                # ← deduct fee
            release_amount = self.short_position * self.short_entry
            self.close_trade(live_price, "COVER", pnl=net_pnl, release_amount=release_amount)
            self.short_position = 0
            self.short_entry = 0
            trade = {
                "type": "COVER",
                "price": round(live_price, 2),
                "strategy": strategy_name,
                "pnl": round(net_pnl, 2),
                "fee": round(fee, 4),
                "capital_after": round(self.capital, 2)
            }

        portfolio_value = self.capital + self.position * price
        self.equity_curve.append(round(portfolio_value, 2))

        if trade:
            self.trades.append(trade)
        return trade

    def get_avg_buy_price(self):
        buys = [t['price'] for t in self.trades if t['type'] == 'BUY']
        return buys[-1] if buys else 0

    def get_portfolio_value(self, current_price):
        # Long position value
        long_value = self.position * current_price
    
        # Short position value — profit if price drops, loss if rises
        if self.short_position > 0:
            short_value = self.short_position * self.short_entry + \
                          (self.short_entry - current_price) * self.short_position
        else:
            short_value = 0
    
        return round(self.capital + long_value + short_value, 2)

    def get_drawdown(self):
        if len(self.equity_curve) < 2:
            return 0
        peak = max(self.equity_curve)
        current = self.equity_curve[-1]
        return round((peak - current) / peak * 100, 2)

    def get_total_fees(self):
        return round(self.total_fees_paid, 2)