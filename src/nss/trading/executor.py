"""Order execution via Alpaca paper trading API."""

from __future__ import annotations

from datetime import date, datetime, timezone

import structlog
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest
from sqlalchemy.orm import Session

from nss.config import get_settings
from nss.models.trading import PaperOrder, Signal

logger = structlog.get_logger(__name__)


def get_trading_client() -> TradingClient:
    """Create Alpaca trading client (paper)."""
    settings = get_settings()
    return TradingClient(
        api_key=settings.alpaca_api_key,
        secret_key=settings.alpaca_secret_key,
        paper=True,
    )


def execute_signals(
    session: Session,
    signals: list[Signal],
    capital: float | None = None,
) -> list[PaperOrder]:
    """Execute trading signals as market orders on Alpaca paper.

    Args:
        session: Database session.
        signals: List of Signal objects to execute.
        capital: Total portfolio capital for position sizing.

    Returns:
        List of PaperOrder objects.
    """
    client = get_trading_client()

    if capital is None:
        account = client.get_account()
        capital = float(account.equity)

    orders = []

    for signal in signals:
        try:
            # Calculate position size
            position_value = abs(signal.target_weight) * capital
            # Get current price for share calculation
            # Using a simple approach: submit dollar-based order
            side = OrderSide.BUY if signal.direction == 1 else OrderSide.SELL
            qty = max(1, int(position_value / _get_approx_price(client, signal.ticker)))

            request = MarketOrderRequest(
                symbol=signal.ticker,
                qty=qty,
                side=side,
                time_in_force=TimeInForce.DAY,
            )

            alpaca_order = client.submit_order(request)

            order = PaperOrder(
                trade_date=signal.trade_date,
                ticker=signal.ticker,
                side=side.value,
                qty=qty,
                order_type="market",
                alpaca_order_id=str(alpaca_order.id),
                status="submitted",
                signal_id=signal.id,
                submitted_at=datetime.now(timezone.utc),
            )
            session.add(order)
            orders.append(order)

            logger.info(
                "order_submitted",
                ticker=signal.ticker,
                side=side.value,
                qty=qty,
                alpaca_id=str(alpaca_order.id),
            )

        except Exception as e:
            order = PaperOrder(
                trade_date=signal.trade_date,
                ticker=signal.ticker,
                side="buy" if signal.direction == 1 else "sell",
                qty=0,
                order_type="market",
                status="failed",
                signal_id=signal.id,
                submitted_at=datetime.now(timezone.utc),
                error_message=str(e),
            )
            session.add(order)
            orders.append(order)
            logger.exception("order_failed", ticker=signal.ticker)

    session.commit()
    logger.info("execution_complete", total=len(orders), submitted=sum(1 for o in orders if o.status == "submitted"))
    return orders


def reconcile_orders(session: Session, orders: list[PaperOrder]) -> None:
    """Check order status and update fill information."""
    client = get_trading_client()

    for order in orders:
        if order.status != "submitted" or not order.alpaca_order_id:
            continue

        try:
            alpaca_order = client.get_order_by_id(order.alpaca_order_id)
            order.status = alpaca_order.status.value

            if alpaca_order.filled_avg_price is not None:
                order.filled_price = float(alpaca_order.filled_avg_price)
            if alpaca_order.filled_qty is not None:
                order.filled_qty = int(alpaca_order.filled_qty)
            if alpaca_order.filled_at:
                order.filled_at = alpaca_order.filled_at

            logger.info(
                "order_reconciled",
                ticker=order.ticker,
                status=order.status,
                filled_price=order.filled_price,
            )
        except Exception:
            logger.exception("reconciliation_failed", alpaca_id=order.alpaca_order_id)

    session.commit()


_data_client_cache: StockHistoricalDataClient | None = None


def _get_data_client() -> StockHistoricalDataClient:
    """Get or create a cached Alpaca data client."""
    global _data_client_cache
    if _data_client_cache is None:
        settings = get_settings()
        _data_client_cache = StockHistoricalDataClient(
            api_key=settings.alpaca_api_key,
            secret_key=settings.alpaca_secret_key,
        )
    return _data_client_cache


def _get_approx_price(client: TradingClient, ticker: str) -> float:
    """Get approximate current price for position sizing.

    Raises:
        RuntimeError: If price cannot be retrieved after retries.
    """
    last_err = None
    for attempt in range(3):
        try:
            from alpaca.data.requests import StockLatestBarRequest

            data_client = _get_data_client()
            bar = data_client.get_stock_latest_bar(
                StockLatestBarRequest(symbol_or_symbols=ticker)
            )
            if isinstance(bar, dict):
                price = float(bar[ticker].close)
            else:
                price = float(bar.close)
            if price <= 0:
                raise ValueError(f"Invalid price {price} for {ticker}")
            return price
        except Exception as e:
            last_err = e
            logger.warning(
                "price_fetch_retry",
                ticker=ticker,
                attempt=attempt + 1,
                error=str(e),
            )
    raise RuntimeError(
        f"Cannot retrieve price for {ticker} after 3 attempts: {last_err}"
    )
