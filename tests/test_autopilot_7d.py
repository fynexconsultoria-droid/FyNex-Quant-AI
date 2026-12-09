"""Testes do Pacote Autopiloto 7 Dias (sync 4h, FRED/backup 24h com rotação 7d, watchdog Algo Trading MT5)."""

from __future__ import annotations

import os
import time

from core.database import TradingDatabase
from core.infra import autopilot_maintenance as ap
from core.infra.sqlite import connect_sqlite


def test_autopilot_runs_schedules_rotates_backups_and_alerts_mt5_algo_trading(tmp_path, monkeypatch):
    db_path = str(tmp_path / "autopilot.db")
    bak_dir = str(tmp_path / "backups")
    TradingDatabase(db_path)
    ap.reset_autopilot_runtime_state()

    # Pré-popula 8 backups antigos para provar rotação automática mantendo apenas 7
    os.makedirs(bak_dir, exist_ok=True)
    for i in range(8):
        p = os.path.join(bak_dir, f"trading_data_2026110{i + 1}.db")
        with open(p, "wb") as f:
            f.write(b"old")
        os.utime(p, (1_700_000_000 + i * 100, 1_700_000_000 + i * 100))

    # Simula MT5 conectado com botão "Algo Trading" DESATIVADO (vermelho)
    mt5_state = {"algo_on": False}
    monkeypatch.setattr(
        "core.mt5.get_mt5_account_summary",
        lambda: {
            "connected": True,
            "account_type": "DEMO",
            "login": 480729600,
            "algo_trading_enabled": mt5_state["algo_on"],
        },
    )
    monkeypatch.setattr("core.intelligence.microstructure.MicrostructureStore.sync_live_mt5_spreads", lambda self: {"BTC/USDT": 0.01})
    monkeypatch.setattr("core.notifications.daily_summary.maybe_send_scheduled_daily_summary", lambda **k: False)

    alerts_sent = []
    t0 = 1_796_800_000.0
    evs1 = ap.run_autopilot_tick(
        db_path=db_path,
        backup_dir=bak_dir,
        now_ts=t0,
        probe_network=False,
        notify_fn=alerts_sent.append,
    )
    tasks1 = {e["task"] for e in evs1}
    assert "mt5_algo_trading_disabled" in tasks1
    assert "microstructure_4h_sync" in tasks1
    assert "macro_calendar_24h_sync" in tasks1
    assert "sqlite_daily_backup_and_maintenance" in tasks1
    assert any("ALGO TRADING DESATIVADO" in m for m in alerts_sent)

    # Backup online criado está íntegro e rotação manteve exatamente 7 arquivos
    bak_files = sorted(f for f in os.listdir(bak_dir) if f.startswith("trading_data_") and f.endswith(".db"))
    assert len(bak_files) == 7
    newest = max((os.path.join(bak_dir, f) for f in bak_files), key=os.path.getmtime)
    conn = connect_sqlite(newest, readonly=True)
    try:
        assert conn.execute("PRAGMA integrity_check;").fetchone()[0] == "ok"
    finally:
        conn.close()

    # 2º tick 5 minutos depois: NÃO repete sync 4h, sync 24h, backup nem alerta Algo Trading!
    evs2 = ap.run_autopilot_tick(
        db_path=db_path,
        backup_dir=bak_dir,
        now_ts=t0 + 300.0,
        probe_network=False,
        notify_fn=alerts_sent.append,
    )
    assert evs2 == []

    # Reativa botão Algo Trading no MT5 -> deve avisar recuperação imediatamente!
    mt5_state["algo_on"] = True
    evs3 = ap.run_autopilot_tick(
        db_path=db_path,
        backup_dir=bak_dir,
        now_ts=t0 + 360.0,
        probe_network=False,
        notify_fn=alerts_sent.append,
    )
    assert any(e["task"] == "mt5_algo_trading_recovered" for e in evs3)
    assert any("ALGO TRADING REATIVADO" in m for m in alerts_sent)

    # 4h+ depois: dispara novamente SOMENTE o sync 4h de microestrutura (não o 24h)
    evs4 = ap.run_autopilot_tick(
        db_path=db_path,
        backup_dir=bak_dir,
        now_ts=t0 + 4 * 3600.0 + 60.0,
        probe_network=False,
        notify_fn=alerts_sent.append,
    )
    tasks4 = {e["task"] for e in evs4}
    assert "microstructure_4h_sync" in tasks4
    assert "sqlite_daily_backup_and_maintenance" not in tasks4
    assert time.time() > 0
