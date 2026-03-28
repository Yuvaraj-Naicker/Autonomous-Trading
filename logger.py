import sqlite3
import json
from datetime import datetime

DB = "trading_log.db"

def init_db():
    conn = sqlite3.connect(DB)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS trades
                 (id INTEGER PRIMARY KEY, timestamp TEXT,
                  type TEXT, price REAL, strategy TEXT,
                  pnl REAL, capital_after REAL)''')
    c.execute('''CREATE TABLE IF NOT EXISTS corrections
                 (id INTEGER PRIMARY KEY, timestamp TEXT,
                  root_cause TEXT, fix_applied TEXT,
                  before_state TEXT, after_state TEXT)''')
    conn.commit()
    conn.close()

def log_trade(trade: dict):
    conn = sqlite3.connect(DB)
    c = conn.cursor()
    c.execute('''INSERT INTO trades
                 (timestamp, type, price, strategy, pnl, capital_after)
                 VALUES (?,?,?,?,?,?)''',
              (datetime.now().isoformat(), trade['type'], trade['price'],
               trade['strategy'], trade['pnl'], trade['capital_after']))
    conn.commit()
    conn.close()

def log_correction(correction: dict):
    conn = sqlite3.connect(DB)
    c = conn.cursor()
    c.execute('''INSERT INTO corrections
                 (timestamp, root_cause, fix_applied, before_state, after_state)
                 VALUES (?,?,?,?,?)''',
              (datetime.now().isoformat(),
               correction['root_cause'],
               correction['fix_applied'],
               json.dumps(correction['before']),
               json.dumps(correction['after'])))
    conn.commit()
    conn.close()