from bandit import MultiArmedBandit

# Global bandit instance shared across correction calls
_bandit = None

def get_bandit(strategies=None):
    global _bandit
    if _bandit is None:
        _bandit = MultiArmedBandit(strategies or ["MA", "RSI", "MACD"])
        _bandit.load()  # load previous session if exists
    return _bandit


def apply_correction(diagnosis, strategy_weights, position_size, corrections_log):
    root_cause = diagnosis['root_cause']
    confidence = diagnosis.get('confidence', 0.5)
    bandit     = get_bandit(list(strategy_weights.keys()))

    before = {
        'weights':       dict(strategy_weights),
        'position_size': position_size
    }

    # ── Convert critic result to bandit reward ─────────
    # reward signal: positive = good, negative = bad
    reward_map = {
        'overtrading':     -0.3,
        'parameter_drift': -0.2,
        'regime_shift':    -0.4,
        'timing_lag':      -0.2,
        'circuit_breaker': -0.8,
    }
    current_strategy = max(strategy_weights, key=strategy_weights.get)
    reward = reward_map.get(root_cause, -0.1) * confidence
    bandit.update(current_strategy, reward)

    # ── Let bandit pick next strategy ─────────────────
    next_strategy = bandit.select()
    print(f"  🎰 Bandit selected: {next_strategy} "
          f"(weights: {bandit.get_weights()})")

    # ── Apply correction based on root cause ──────────
    if root_cause in ('parameter_drift', 'regime_shift', 'overtrading', 'timing_lag'):
        strategy_weights = bandit.get_weights()
        # Boost selected strategy
        strategy_weights[next_strategy] = max(strategy_weights.values()) + 0.2
        # Normalize
        total = sum(strategy_weights.values())
        strategy_weights = {k: round(v/total, 3) for k, v in strategy_weights.items()}
        position_size    = max(0.05, position_size - 0.01)
        fix = f"Bandit selected {next_strategy} (root: {root_cause}, confidence: {confidence})"

    elif root_cause == 'circuit_breaker':
        fix = "All trading halted — circuit breaker triggered"

    else:
        strategy_weights = bandit.get_weights()
        fix = f"Bandit rotated to {next_strategy} — unknown issue"

    after = {
        'weights':       dict(strategy_weights),
        'position_size': position_size
    }

    corrections_log.append({
        'root_cause':  root_cause,
        'fix_applied': fix,
        'before':      before,
        'after':       after
    })

    # Save bandit state after every correction
    bandit.save()

    return strategy_weights, position_size


def get_bandit_report():
    bandit = get_bandit()
    return bandit.get_report()