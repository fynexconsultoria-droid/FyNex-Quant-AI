"""Schemas Pydantic e padrões de validação da API do Dashboard (FyNex Quant AI)."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

SYMBOL_PATTERN = r"^[A-Z0-9]{2,10}/[A-Z0-9]{2,10}$"
TIMEFRAME_PATTERN = r"^(1m|3m|5m|15m|30m|1h|4h|1d)$"
OPERATIONAL_TIMEFRAME_PATTERN = r"^(4h|1d)$"
ACCOUNT_PATTERN = r"^(demo|live)$"


class LiveOrderDecisionPayload(BaseModel):
    note: str = ""


class PromoteModelPayload(BaseModel):
    symbol: str = Field(default="AAPL/USD", pattern=SYMBOL_PATTERN)
    timeframe: str = Field(default="4h", pattern=TIMEFRAME_PATTERN)
    version: Optional[int] = Field(default=None, ge=1)
    notes: str = ""


class AccountPolicyPayload(BaseModel):
    auto_promote_to_live: bool = True
    demo_always_on_training: Optional[bool] = None
    live_high_potential_only: Optional[bool] = None
    live_min_confidence_pct: Optional[int] = None
    live_min_potential_score: Optional[int] = None
    live_micro_compound_enabled: Optional[bool] = None
    live_compound_alloc_pct: Optional[int] = None
    symbol: Optional[str] = None
    timeframe: Optional[str] = None


class XTBOrderPayload(BaseModel):
    symbol: str
    side: str
    lots: float = Field(..., gt=0, le=100, allow_inf_nan=False)
    leverage: int = Field(default=20, ge=1, le=200)
    sl_price: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False)
    tp_price: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False)


class CopilotStatusPayload(BaseModel):
    status: str


class TelegramConfigPayload(BaseModel):
    bot_token: str = ""
    chat_id: str = ""
    public_site_url: Optional[str] = None
    assistant_enabled: Optional[bool] = None
    connectivity_alerts_enabled: Optional[bool] = None
    market_pulse_enabled: Optional[bool] = None
    market_pulse_minutes: Optional[int] = Field(default=None, ge=30, le=1440)
    send_test: bool = False


class TelegramReportPayload(BaseModel):
    kind: str = Field(default="servidor", min_length=2, max_length=32)


class WhatsAppConfigPayload(BaseModel):
    phone: str = ""
    apikey: str = ""
    enabled: bool = True
    daily_report_hour: int = Field(default=21, ge=0, le=23)
    send_test: bool = False


class AiChatPayload(BaseModel):
    message: str
    symbol: str = Field(default="AAPL/USD", pattern=SYMBOL_PATTERN)
    timeframe: str = Field(default="4h", pattern=TIMEFRAME_PATTERN)


class AiTrainSchedulePayload(BaseModel):
    enabled: bool = True
    interval_minutes: int = Field(default=60, ge=60, le=1440)
    symbol: Optional[str] = None
    timeframe: Optional[str] = None
    candles: Optional[int] = None


class AiGoalUpdatePayload(BaseModel):
    code: str = Field(..., min_length=3, max_length=60)
    target_value: float = Field(..., gt=0, le=1_000_000, allow_inf_nan=False)


class AiCustomGoalPayload(BaseModel):
    code: str = Field(..., min_length=3, max_length=48)
    title: str = Field(..., min_length=3, max_length=80)
    target_value: float = Field(..., gt=0, le=10_000_000, allow_inf_nan=False)
    unit: str = Field(default="USD", min_length=1, max_length=16)
    step_mult: float = Field(default=1.5, ge=1.05, le=5.0, allow_inf_nan=False)
    xp_reward: int = Field(default=300, ge=50, le=5000)
    description: str = Field(default="", max_length=220)


class MicroBankrollConfigPayload(BaseModel):
    enabled: Optional[bool] = None
    initial_brl: Optional[float] = Field(default=None, ge=50.0, le=100_000.0, allow_inf_nan=False)
    target_multiplier: Optional[float] = Field(default=None, ge=1.2, le=10.0, allow_inf_nan=False)
    account_type: Optional[str] = Field(default=None, pattern="^(standard|cent)$")
    usd_brl_rate: Optional[float] = Field(default=None, ge=3.0, le=10.0, allow_inf_nan=False)
    lock_on_target: Optional[bool] = None
    auto_advance_cycle: Optional[bool] = None
    reset_cycle: bool = False


class BrokerConfigPayload(BaseModel):
    login: Optional[str] = ""
    password: Optional[str] = ""
    server: Optional[str] = ""
    is_demo: bool = True
    trading_mode: str = "demo"
    default_lot: float = Field(default=0.05, gt=0, le=50, allow_inf_nan=False)
    terminal_path: Optional[str] = ""
    symbol_suffix: Optional[str] = ""


class BrokerTestPayload(BaseModel):
    login: Optional[str] = None
    password: Optional[str] = None
    server: Optional[str] = None
    terminal_path: Optional[str] = None


class BrokerOrderPayload(BaseModel):
    symbol: str = Field(..., min_length=3, max_length=24)
    side: str = Field(..., min_length=3, max_length=4)
    lots: float = Field(default=0.05, gt=0, le=5.0, allow_inf_nan=False)
    sl_price: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False)
    tp_price: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False)
    comment: str = Field(default="FyNex Quant AI", max_length=31)
