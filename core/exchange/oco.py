"""
Gestão de Ordens OCO de Proteção Binance Spot (FyNex Quant AI)
==============================================================
Envio, consulta (incluindo fills parciais e taxas) e cancelamento de ordens OCO.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

import ccxt

from core.exchange._bridge import bc_fn as _bc_fn
from core.exchange.connection import call_with_retry

logger = logging.getLogger("BinanceClient")


def place_protective_oco(
    exchange: ccxt.binance,
    symbol: str,
    quantity: float,
    take_profit_price: float,
    stop_price: float,
    stop_limit_offset_pct: float = 0.003,
) -> Dict[str, Any]:
    """Envia ordem OCO de venda (LIMIT_MAKER no TP + STOP_LOSS_LIMIT no SL)."""
    from core.exchange.execution import (
        _base_asset,
        _is_testnet_exchange,
        generate_client_order_id,
        get_free_balance,
    )

    try:
        testnet = _is_testnet_exchange(exchange)
        call_with_retry(lambda: exchange.load_markets(), exchange=exchange, testnet=testnet, max_attempts=2)
        market = exchange.market(symbol)
        base = _base_asset(symbol)
        free_base = _bc_fn("get_free_balance", get_free_balance)(exchange, base)
        qty = exchange.amount_to_precision(symbol, min(quantity, free_base))

        try:
            ticker = call_with_retry(
                lambda: exchange.fetch_ticker(symbol), exchange=exchange, testnet=testnet, max_attempts=2
            )
            cur = float(ticker.get("last") or 0.0)
            if cur > 0:
                if take_profit_price <= cur:
                    take_profit_price = cur * 1.002
                if stop_price >= cur:
                    stop_price = cur * 0.998
        except Exception:
            pass

        stop_limit_price = stop_price * (1.0 - stop_limit_offset_pct)
        list_cid = generate_client_order_id("fynexoco")
        params = {
            "symbol": market["id"],
            "listClientOrderId": list_cid,
            "side": "SELL",
            "quantity": qty,
            "aboveType": "LIMIT_MAKER",
            "abovePrice": exchange.price_to_precision(symbol, take_profit_price),
            "belowType": "STOP_LOSS_LIMIT",
            "belowStopPrice": exchange.price_to_precision(symbol, stop_price),
            "belowPrice": exchange.price_to_precision(symbol, stop_limit_price),
            "belowTimeInForce": "GTC",
        }
        try:
            response = call_with_retry(
                lambda: exchange.privatePostOrderListOco(params),
                exchange=exchange,
                testnet=testnet,
                max_attempts=1,
                allow_mirror_failover=False,
            )
        except (ccxt.NetworkError, ccxt.RequestTimeout) as net_err:
            logger.warning(f"⚠️ Timeout ao enviar OCO [{list_cid}]: {net_err}. Tentando reconciliar na Binance...")
            try:
                response = call_with_retry(
                    lambda: exchange.privateGetOrderList({"origClientOrderId": list_cid}),
                    exchange=exchange,
                    testnet=testnet,
                    max_attempts=2,
                )
            except Exception:
                raise net_err

        raw_list_id = response.get("orderListId") if isinstance(response, dict) else None
        if raw_list_id is None or str(raw_list_id).strip() in ("", "None"):
            return {"success": False, "message": f"Binance retornou orderListId inválido na OCO: {raw_list_id}"}
        list_id = str(raw_list_id)
        logger.info(
            f"🛡️ OCO de proteção enviada (orderListId={list_id}) | TP {params['abovePrice']} | "
            f"Stop {params['belowStopPrice']} / Limite {params['belowPrice']} | Qtd {qty}"
        )
        return {
            "success": True,
            "order_list_id": list_id,
            "take_profit_price": float(params["abovePrice"]),
            "stop_price": float(params["belowStopPrice"]),
            "raw": response,
        }
    except Exception as e:
        logger.error(f"Falha ao enviar OCO de proteção: {e}")
        return {"success": False, "message": str(e)}


def get_oco_status(exchange: ccxt.binance, symbol: str, order_list_id: str) -> Dict[str, Any]:
    """Consulta o status de uma OCO na Binance (incluindo fills parciais e taxas)."""
    from core.exchange.execution import _is_testnet_exchange, _quote_asset, quote_fee_from_order

    try:
        testnet = _is_testnet_exchange(exchange)
        response = call_with_retry(
            lambda: exchange.privateGetOrderList({"orderListId": order_list_id}),
            exchange=exchange,
            testnet=testnet,
            max_attempts=2,
        )
        list_status = response.get("listOrderStatus")
        result: Dict[str, Any] = {
            "success": True,
            "list_status": list_status,
            "filled": False,
            "partially_filled": False,
            "fee_usd": 0.0,
        }
        quote = _quote_asset(symbol) if "/" in symbol else "USDT"

        if list_status != "ALL_DONE":
            for leg in response.get("orders", []):
                try:
                    order = call_with_retry(
                        lambda lid=str(leg["orderId"]): exchange.fetch_order(lid, symbol),
                        exchange=exchange,
                        testnet=testnet,
                        max_attempts=1,
                    )
                    fqty = float(order.get("filled") or 0.0)
                    if fqty > 0:
                        result["partially_filled"] = True
                        result["partial_quantity"] = fqty
                        result["order_id"] = str(order.get("id"))
                        result["price"] = float(order.get("average") or order.get("price") or 0.0)
                        result["fee_usd"] = quote_fee_from_order(order, quote)
                        break
                except Exception:
                    continue
            return result

        for leg in response.get("orders", []):
            order = call_with_retry(
                lambda lid=str(leg["orderId"]): exchange.fetch_order(lid, symbol),
                exchange=exchange,
                testnet=testnet,
                max_attempts=2,
            )
            fqty = float(order.get("filled") or 0.0)
            if fqty > 0:
                info_type = str(order.get("info", {}).get("type", "")).upper()
                rem_qty = float(order.get("remaining") or 0.0)
                result.update({
                    "filled": True,
                    "partially_filled": rem_qty > 1e-12,
                    "remaining": rem_qty,
                    "order_id": str(order.get("id")),
                    "price": float(order.get("average") or order.get("price") or 0.0),
                    "quantity": fqty,
                    "fee_usd": quote_fee_from_order(order, quote),
                    "reason": "TAKE_PROFIT" if info_type == "LIMIT_MAKER" else "STOP_LOSS",
                })
                break
        return result
    except Exception as e:
        return {"success": False, "message": str(e)}


def cancel_oco(exchange: ccxt.binance, symbol: str, order_list_id: str) -> Dict[str, Any]:
    """Cancela uma ordem OCO aberta na Binance."""
    from core.exchange.execution import _is_testnet_exchange

    try:
        testnet = _is_testnet_exchange(exchange)
        call_with_retry(lambda: exchange.load_markets(), exchange=exchange, testnet=testnet, max_attempts=2)
        market = exchange.market(symbol)
        call_with_retry(
            lambda: exchange.privateDeleteOrderList({"symbol": market["id"], "orderListId": order_list_id}),
            exchange=exchange,
            testnet=testnet,
            max_attempts=2,
            allow_mirror_failover=False,
        )
        logger.info(f"OCO {order_list_id} cancelada.")
        return {"success": True}
    except Exception as e:
        logger.warning(f"Falha ao cancelar OCO {order_list_id}: {e}")
        return {"success": False, "message": str(e)}
