import math
import json
from datetime import datetime


class MultiArmedBandit:
    """
    UCB1 (Upper Confidence Bound) algorithm for strategy selection.
    Balances exploration (trying all strategies) vs exploitation
    (using the best known strategy).
    """

    def __init__(self, strategies: list):
        self.strategies = strategies
        self.counts     = {s: 0     for s in strategies}  # times selected
        self.rewards    = {s: 0.0   for s in strategies}  # total reward
        self.history    = []                               # full audit trail
        self.total_rounds = 0

    def select(self) -> str:
        """Pick best strategy using UCB1 formula."""
        self.total_rounds += 1

        # Exploration phase — try each strategy at least once
        for s in self.strategies:
            if self.counts[s] == 0:
                return s

        # Exploitation phase — UCB1 formula
        # UCB1 = avg_reward + sqrt(2 * ln(total) / count)
        # Higher score = better strategy to try next
        ucb_scores = {}
        for s in self.strategies:
            avg_reward  = self.rewards[s] / self.counts[s]
            exploration = math.sqrt(2 * math.log(self.total_rounds) / self.counts[s])
            ucb_scores[s] = avg_reward + exploration

        best = max(ucb_scores, key=ucb_scores.get)

        self.history.append({
            "round":     self.total_rounds,
            "selected":  best,
            "scores":    {s: round(v, 4) for s, v in ucb_scores.items()},
            "timestamp": datetime.now().strftime("%H:%M:%S")
        })

        return best

    def update(self, strategy: str, reward: float):
        """
        Feed result back to bandit after each review cycle.
        reward = win_rate normalized to [-1, 1] range
        """
        self.counts[strategy]  += 1
        self.rewards[strategy] += reward

        print(f"  🎰 Bandit update: {strategy} | reward={reward:.3f} | "
              f"avg={self.rewards[strategy]/self.counts[strategy]:.3f} | "
              f"pulls={self.counts[strategy]}")

    def get_weights(self) -> dict:
        """Convert bandit scores to strategy weights for compatibility."""
        total = sum(max(self.rewards[s], 0.01) for s in self.strategies)
        return {
            s: round(max(self.rewards[s], 0.01) / total, 3)
            for s in self.strategies
        }

    def get_report(self) -> dict:
        return {
            "counts":        self.counts,
            "avg_rewards":   {
                s: round(self.rewards[s] / max(self.counts[s], 1), 4)
                for s in self.strategies
            },
            "final_weights": self.get_weights(),
            "total_rounds":  self.total_rounds
        }

    def save(self, path="bandit_state.json"):
        """Persist bandit state so it learns across sessions."""
        with open(path, "w") as f:
            json.dump({
                "counts":  self.counts,
                "rewards": self.rewards,
                "total_rounds": self.total_rounds
            }, f, indent=2)
        print(f"💾 Bandit state saved → {path}")

    def load(self, path="bandit_state.json"):
        """Load previous session's learning."""
        try:
            with open(path) as f:
                state = json.load(f)
            self.counts       = state["counts"]
            self.rewards      = state["rewards"]
            self.total_rounds = state["total_rounds"]
            print(f"📂 Bandit state loaded from {path}")
        except FileNotFoundError:
            print("📂 No previous bandit state — starting fresh")