import ollama
import json
import re

def diagnose(trades: list, market_context: dict, critic_report: dict) -> dict:
    if len(trades) < 5:
        return {
            "root_cause": "insufficient_data",
            "evidence": "Need at least 5 trades to diagnose.",
            "fix": "Continue trading to gather more data.",
            "confidence": 0.0
        }

    prompt = f"""
You are an expert trading system forensics analyst.
Analyze the performance data below and identify exactly WHY the trading agent underperformed.

CRITIC REPORT:
- Win Rate: {critic_report.get('win_rate')}%
- Total PnL: {critic_report.get('total_pnl')}
- Max Drawdown: {critic_report.get('max_drawdown')}%
- Sharpe Ratio: {critic_report.get('sharpe')}
- Grade: {critic_report.get('grade')}

LAST 10 TRADES:
{json.dumps(trades[-10:], indent=2)}

MARKET CONTEXT:
{json.dumps(market_context, indent=2)}

Pick EXACTLY ONE root cause from this list:
- "regime_shift": market changed character (e.g., trending to sideways)
- "parameter_drift": strategy thresholds no longer match current volatility
- "overtrading": too many low-quality signals
- "timing_lag": signals generated too late after the move already happened

Respond ONLY in valid JSON, no extra text:
{{
  "root_cause": "<one from the list above>",
  "evidence": "<one clear sentence explaining the evidence>",
  "fix": "<exact parameter to change and how, e.g. increase MA window from 10 to 20>",
  "confidence": <float between 0.0 and 1.0>
}}
"""

    try:
        response = ollama.chat(
            model="deepseek-r1:7b",
            messages=[{"role": "user", "content": prompt}]
        )
        raw = response['message']['content']
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        if match:
            return json.loads(match.group())
    except Exception as e:
        pass

    return {
        "root_cause": "unknown",
        "evidence": "Could not parse LLM response.",
        "fix": "Manual review required.",
        "confidence": 0.0
    }