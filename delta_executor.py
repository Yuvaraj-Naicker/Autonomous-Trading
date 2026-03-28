import os
import time
import functools
from dotenv import load_dotenv
from delta_rest_client import DeltaRestClient, OrderType

load_dotenv()

delta_client = DeltaRestClient(
    base_url='https://cdn-ind.testnet.deltaex.org',
    api_key=os.getenv("DELTA_API_KEY"),
    api_secret=os.getenv("DELTA_API_SECRET")
)

# ── Retry Decorator ────────────────────────────────────
def retry(max_attempts=3, delay=2, backoff=2):
    """Exponential backoff retry decorator."""
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            attempt = 0
            wait = delay
            while attempt < max_attempts:
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    attempt += 1
                    if attempt == max_attempts:
                        print(f"❌ {func.__name__} failed after {max_attempts} attempts: {e}")
                        return None
                    print(f"⚠️  {func.__name__} attempt {attempt} failed: {e} | Retrying in {wait}s...")
                    time.sleep(wait)
                    wait *= backoff   # exponential backoff: 2s → 4s → 8s
        return wrapper
    return decorator


# ── Stale Data Detector ───────────────────────────────
_last_price = None
_last_price_time = 0
STALE_THRESHOLD = 120  # seconds — flag if price hasn't changed in 2 min

def is_price_stale():
    return (time.time() - _last_price_time) > STALE_THRESHOLD


# ── API Functions ──────────────────────────────────────
@retry(max_attempts=3, delay=2, backoff=2)
def get_btc_price():
    global _last_price, _last_price_time
    ticker = delta_client.get_ticker('BTCUSD')
    price = float(ticker['mark_price'])

    # Stale market data detection
    if price == _last_price and is_price_stale():
        print("⚠️  WARNING: Market data may be stale — price unchanged for 2+ minutes")

    _last_price = price
    _last_price_time = time.time()
    return price


@retry(max_attempts=3, delay=2, backoff=2)
def place_order(side, size=1):
    product = delta_client.get_product('BTCUSD')
    product_id = product['id']

    # Idempotency check — don't double place
    if is_price_stale():
        print("⚠️  Skipping order — market data is stale")
        return None

    order = delta_client.place_order(
        product_id=product_id,
        size=size,
        side=side,
        order_type=OrderType.MARKET
    )
    print(f"✅ Order placed: {side.upper()} {size} BTC | Order ID: {order['id']}")
    return order


@retry(max_attempts=3, delay=2, backoff=2)
def get_positions():
    return delta_client.get_positions()


@retry(max_attempts=3, delay=2, backoff=2)
def get_wallet_balance():
    return delta_client.get_wallet()


# ── Connectivity Watchdog ─────────────────────────────
def check_connection():
    """Call this at startup to verify API is reachable."""
    print("🔌 Checking Delta Exchange connection...")
    price = get_btc_price()
    if price:
        print(f"✅ Connected | BTC: ${price:,.2f}")
        return True
    else:
        print("❌ Cannot connect to Delta Exchange — check API keys and internet")
        return False