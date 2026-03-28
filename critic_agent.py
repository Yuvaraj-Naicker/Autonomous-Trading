import numpy as np
import sqlite3
from datetime import datetime


class CriticAgent:
    def __init__(self, target_return=5.0, max_drawdown=5.0):
        self.target_return = target_return
        self.max_drawdown = max_drawdown
        self.position_size_multiplier = 1.0
        self.reduced_risk_mode = False
        self.gate_failures = []
        self.weight_history = []
        self.review_count = 0
        self._init_db()

    # ─────────────────────────────────────────
    # SQLite Setup
    # ─────────────────────────────────────────
    def _init_db(self):
        conn = sqlite3.connect("autonomy_trail.db")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS gate_log (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                review_no INTEGER,
                gate      TEXT,
                result    TEXT,
                correction TEXT,
                before_val TEXT,
                after_val  TEXT
            )
        """)
        conn.commit()
        conn.close()

    def _log_gate(self, gate, result, correction, before_val, after_val):
        conn = sqlite3.connect("autonomy_trail.db")
        conn.execute(
            "INSERT INTO gate_log VALUES (NULL,?,?,?,?,?,?,?)",
            (
                datetime.now().isoformat(),
                self.review_count,
                gate,
                result,
                correction,
                str(before_val),
                str(after_val),
            ),
        )
        conn.commit()
        conn.close()

    # ─────────────────────────────────────────
    # Sharpe Ratio
    # ─────────────────────────────────────────
    def compute_sharpe(self, returns):
        if len(returns) < 2:
            return 0.0
        arr = np.array(returns)
        avg = np.mean(arr)
        std = np.std(arr)
        return round((avg / std) * (252 ** 0.5), 2) if std > 0 else 0.0

    # ─────────────────────────────────────────
    # Anomaly Detection
    # ─────────────────────────────────────────
    def detect_anomalies(self, trades):
        anomalies = []
        closed = [t for t in trades if t.get("pnl", 0) != 0]
        if not closed:
            return anomalies
        pnls = [abs(t["pnl"]) for t in closed]
        avg_pnl = np.mean(pnls) if pnls else 1
        for t in closed:
            if abs(t["pnl"]) > avg_pnl * 3:
                ratio = round(abs(t["pnl"]) / avg_pnl, 1)
                anomalies.append({
                    "severity": "MEDIUM",
                    "type": "PNL_OUTLIER",
                    "message": f"Trade PnL ${t['pnl']:.2f} is {ratio}x avg — possible slippage spike",
                    "action": "review_slippage",
                })
        return anomalies

    # ─────────────────────────────────────────
    # Main Review — called every 10 trades
    # ─────────────────────────────────────────
    def review(self, trades, capital, strategy_name, bandit=None):
        self.review_count += 1
        self.gate_failures = []

        closed = [t for t in trades if t.get("pnl", 0) != 0]
        if not closed:
            print("  ℹ️  Critic: No closed trades to review yet.")
            return "PASS", []

        pnls        = [t["pnl"] for t in closed]
        wins        = [p for p in pnls if p > 0]
        losses      = [p for p in pnls if p < 0]
        win_rate    = len(wins) / len(pnls) * 100
        total_pnl   = sum(pnls)
        period_ret  = total_pnl / capital * 100
        returns_pct = [p / capital for p in pnls]
        sharpe      = self.compute_sharpe(returns_pct)
        anomalies   = self.detect_anomalies(trades)

        # Running drawdown
        equity = capital
        peak   = capital
        max_dd = 0.0
        for p in pnls:
            equity += p
            peak    = max(peak, equity)
            dd      = (peak - equity) / peak * 100
            max_dd  = max(max_dd, dd)

        print(f"\n🔍 Critic reviewing trades {len(trades)-9}–{len(trades)}...")

        # ── Anomaly report
        if anomalies:
            print(f"  ⚠️  {len(anomalies)} anomalies detected:")
            for a in anomalies:
                print(f"     [{a['severity']}] {a['type']}: {a['message']}")
                print(f"     → Action: {a['action']}")

        # ── Gate 1: Return Gate
        g1_before = round(period_ret, 2)
        if period_ret < (self.target_return - 20):
            old_mult = round(self.position_size_multiplier, 2)
            self.position_size_multiplier *= 0.90
            self.gate_failures.append("GATE1_RETURN")
            print(f"  ❌ Gate 1 FAIL: Return {period_ret:.1f}% → Position size {old_mult}x → {round(self.position_size_multiplier,2)}x")
            self._log_gate("GATE1_RETURN", "FAIL", "position_size -10%", old_mult, round(self.position_size_multiplier, 2))
        else:
            print(f"  ✅ Gate 1 PASS: Return {period_ret:.1f}%")
            self._log_gate("GATE1_RETURN", "PASS", "none", g1_before, g1_before)

        # ── Gate 2: Drawdown Gate
        g2_before = round(max_dd, 2)
        if max_dd > self.max_drawdown:
            self.gate_failures.append("GATE2_DRAWDOWN")
            print(f"  ❌ Gate 2 FAIL: Drawdown {max_dd:.1f}% > {self.max_drawdown}% → Tightening stops")
            self._log_gate("GATE2_DRAWDOWN", "FAIL", "tighten_stops", g2_before, "stop_loss * 0.8")
        else:
            print(f"  ✅ Gate 2 PASS: Drawdown {max_dd:.1f}%")
            self._log_gate("GATE2_DRAWDOWN", "PASS", "none", g2_before, g2_before)

        # ── Gate 3: Win Rate Gate
        g3_before = round(win_rate, 1)
        if win_rate < 45.0 and bandit:
            self.gate_failures.append("GATE3_WINRATE")
            old_w = bandit.get_weights().get(strategy_name, 0.333)
            bandit.update(strategy_name, reward=-0.5)
            new_w = bandit.get_weights().get(strategy_name, 0.333)
            print(f"  ❌ Gate 3 FAIL: WinRate {win_rate:.1f}% < 45% → Deprioritised {strategy_name} weight {round(old_w,3)}→{round(new_w,3)}")
            self._log_gate("GATE3_WINRATE", "FAIL", f"deprioritise_{strategy_name}", round(old_w,3), round(new_w,3))
        else:
            print(f"  ✅ Gate 3 PASS: Win Rate {win_rate:.1f}%")
            self._log_gate("GATE3_WINRATE", "PASS", "none", g3_before, g3_before)

        # ── Gate 4: Sharpe Ratio Gate
        g4_before = sharpe
        if sharpe < 1.0:
            old_mult = round(self.position_size_multiplier, 2)
            self.position_size_multiplier *= 0.75
            self.reduced_risk_mode = True
            self.gate_failures.append("GATE4_SHARPE")
            print(f"  ❌ Gate 4 FAIL: Sharpe {sharpe} < 1.0 → Reduced-risk mode | Size {old_mult}x → {round(self.position_size_multiplier,2)}x")
            self._log_gate("GATE4_SHARPE", "FAIL", "reduced_risk_mode + size*0.75", old_mult, round(self.position_size_multiplier, 2))
        else:
            self.reduced_risk_mode = False
            print(f"  ✅ Gate 4 PASS: Sharpe {sharpe}")
            self._log_gate("GATE4_SHARPE", "PASS", "none", g4_before, g4_before)

        # ── Dual-gate halt check
        if len(self.gate_failures) >= 2:
            grade = "HALT"
            print(f"  🚨 2+ Gates failed {self.gate_failures} → HALT + Diagnostic Report")
        elif self.gate_failures:
            grade = "WARN ⚠️"
            print(f"  ⚠️  Grade: WARN | Win Rate: {win_rate:.1f}% | PnL: ${total_pnl:.2f}")
        else:
            grade = "PASS ✅"
            print(f"  Grade: {grade} | Win Rate: {win_rate:.1f}% | PnL: ${total_pnl:.2f}")

        if grade == "PASS ✅":
            # Reward good performance — grow position size back
            self.position_size_multiplier = min(1.0, self.position_size_multiplier * 1.1)
            self.reduced_risk_mode = False
            print(f"  📈 Position size restored to {round(self.position_size_multiplier, 2)}x")

        return grade, anomalies

    # ─────────────────────────────────────────
    # Forensics Agent
    # ─────────────────────────────────────────
    def run_forensics(self, trades, volatility):
        print("🧪 Running Forensics Agent...")
        closed = [t for t in trades if t.get("pnl", 0) != 0]
        if not closed:
            return None
        pnls = [t["pnl"] for t in closed]
        std  = np.std(pnls)
        if volatility > 3.0:
            root, fix, conf = "parameter_drift", \
                "Adjust MA window parameters to better handle current high volatility, e.g., increase from 10 to 20", 0.9
        elif std > 50:
            root, fix, conf = "high_variance_pnl", \
                "Reduce position size or widen stop-loss to reduce variance", 0.8
        else:
            root, fix, conf = "regime_mismatch", \
                "Switch strategy to better match current market regime", 0.75
        print(f"  Root Cause: {root}")
        print(f"  Fix: {fix}")
        print(f"  Confidence: {conf}")
        return {"root_cause": root, "fix": fix, "confidence": conf}

    # ─────────────────────────────────────────
    # Get correction action for main loop
    # ─────────────────────────────────────────
    def get_correction_action(self, forensics_result):
        if not forensics_result:
            return None
        root = forensics_result.get("root_cause", "")
        if root in ["parameter_drift", "regime_mismatch"]:
            return "switch_strategy"
        if root == "high_variance_pnl":
            return "reduce_position"
        return None

    # ─────────────────────────────────────────
    # Track bandit weight history (for chart)
    # ─────────────────────────────────────────
    def record_weights(self, trade_num, weights):
        self.weight_history.append({
            "trade": trade_num,
            "MA":   round(weights.get("MA", 0), 3),
            "RSI":  round(weights.get("RSI", 0), 3),
            "MACD": round(weights.get("MACD", 0), 3),
        })