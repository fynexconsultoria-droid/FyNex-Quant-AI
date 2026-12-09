"""Testes de otimização SQLite: PRAGMAs, índices compostos sem duplicatas, planos de query e backup/VACUUM."""

from __future__ import annotations

from core.database import TradingDatabase
from core.infra.sqlite import connect_sqlite, maintain_sqlite_database
from core.markets.xtb_desk import XTBDeskStore


def test_sqlite_pragmas_and_composite_indexes_without_redundancy(tmp_path):
    db_path = str(tmp_path / "opt_test.db")
    TradingDatabase(db_path)
    XTBDeskStore(db_path)

    # Verifica PRAGMAs otimizados em escrita e leitura
    w_conn = connect_sqlite(db_path, readonly=False)
    try:
        assert int(w_conn.execute("PRAGMA cache_size;").fetchone()[0]) == -16000
        assert int(w_conn.execute("PRAGMA temp_store;").fetchone()[0]) == 2
        assert int(w_conn.execute("PRAGMA foreign_keys;").fetchone()[0]) == 1
        assert int(w_conn.execute("PRAGMA mmap_size;").fetchone()[0]) > 0
    finally:
        w_conn.close()

    r_conn = connect_sqlite(db_path, readonly=True)
    try:
        assert int(r_conn.execute("PRAGMA query_only;").fetchone()[0]) == 1
        assert int(r_conn.execute("PRAGMA cache_size;").fetchone()[0]) == -16000
        assert int(r_conn.execute("PRAGMA temp_store;").fetchone()[0]) == 2

        idx_names = {
            r[0]
            for r in r_conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()
        }
        # Índices redundantes legados não devem existir
        for redundant in (
            "idx_candles_lookup",
            "idx_ohlcv_sym_tf_ts",
            "idx_pred_eval",
            "idx_trades_mode",
            "idx_trades_sym_tf",
        ):
            assert redundant not in idx_names

        # Índices compostos de alta performance devem existir
        for expected in (
            "idx_pred_sym_tf_id",
            "idx_trades_mode_exit",
            "idx_shadow_pred_sym_tf_id",
            "idx_xtb_positions_acc_status",
            "idx_xtb_trades_acc_closed",
        ):
            assert expected in idx_names

        # Zero TEMP B-TREE nas queries quentes
        hot_queries = [
            "SELECT * FROM ohlcv_candles WHERE symbol='BTC/USDT' AND timeframe='4h' ORDER BY timestamp DESC LIMIT 50",
            "SELECT * FROM predictions WHERE symbol='BTC/USDT' AND timeframe='4h' ORDER BY id DESC LIMIT 20",
            "SELECT * FROM simulated_trades WHERE mode='paper' ORDER BY exit_time DESC LIMIT 20",
            "SELECT * FROM xtb_trades WHERE account='demo' ORDER BY closed_at DESC LIMIT 20",
            "SELECT * FROM xtb_positions WHERE account='demo' AND status='OPEN'",
            "SELECT * FROM shadow_predictions WHERE symbol='BTC/USDT' AND timeframe='4h' ORDER BY id DESC LIMIT 20",
        ]
        for sql in hot_queries:
            plan = " | ".join(r[3] for r in r_conn.execute("EXPLAIN QUERY PLAN " + sql).fetchall())
            assert "TEMP B-TREE" not in plan.upper(), f"TEMP B-TREE inesperado em: {sql} -> {plan}"
            assert "SEARCH " in plan.upper(), f"Full scan inesperado em: {sql} -> {plan}"
    finally:
        r_conn.close()


def test_maintain_sqlite_database_vacuum_and_online_backup(tmp_path):
    db_path = str(tmp_path / "maint_src.db")
    bak_path = str(tmp_path / "backups" / "maint_backup.db")
    db = TradingDatabase(db_path)
    db.set_account_setting("test_key", "ok_value")

    res = maintain_sqlite_database(db_path, vacuum=True, analyze=True, backup_path=bak_path)
    assert res["integrity"] == "ok"
    assert res["freelist_count"] == 0
    assert res["backup_path"] == bak_path

    # Backup online deve estar íntegro e conter os dados persistidos
    b_conn = connect_sqlite(bak_path, readonly=True)
    try:
        assert b_conn.execute("PRAGMA integrity_check;").fetchone()[0] == "ok"
        val = b_conn.execute("SELECT value FROM account_settings WHERE key='test_key'").fetchone()[0]
        assert val == "ok_value"
    finally:
        b_conn.close()
