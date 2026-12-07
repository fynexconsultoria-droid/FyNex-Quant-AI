"""
Testes Automatizados — Fase 4 (Rede Neural FyNex-SeqNet TCN Causal + ONNX Runtime)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from core.ml.onnx_runtime import OnnxSeqNetPredictor, export_seqnet_to_onnx
from core.ml.seqnet import FyNexSeqNet, count_parameters, train_seqnet_fold


def test_seqnet_parameter_budget_and_strict_tcn_causality():
    model = FyNexSeqNet(n_features=45, hidden_dim=48, num_assets=32, num_classes=8, dropout=0.0)
    model.eval()
    n_params = count_parameters(model)
    assert 20_000 <= n_params <= 150_000

    # Prova matemática de causalidade da TCN: alterar o passo futuro t=15 NÃO pode alterar t<=14
    x1 = torch.randn(2, 16, 45)
    x2 = x1.clone()
    x2[:, -1, :] = 99.0  # mutação no último passo
    with torch.no_grad():
        h1 = model.tcn(x1.transpose(1, 2))
        h2 = model.tcn(x2.transpose(1, 2))
    assert torch.allclose(h1[:, :, :-1], h2[:, :, :-1], atol=1e-6)


def test_seqnet_train_onnx_export_parity_and_sha256_tamper_guard(tmp_path):
    rng = np.random.default_rng(123)
    n = 260
    df = pd.DataFrame({
        "f1": rng.normal(0, 1, size=n).astype(np.float32),
        "f2": rng.normal(0, 1, size=n).astype(np.float32),
        "f3": rng.normal(0, 1, size=n).astype(np.float32),
        "f4": rng.normal(0, 1, size=n).astype(np.float32),
        "asset_id": np.zeros(n, dtype=np.float32),
        "asset_class_id": np.ones(n, dtype=np.float32),
    })
    sig = df["f1"].rolling(3).mean().fillna(0.0) + 0.4 * df["f2"]
    df["Target"] = (sig + rng.normal(0, 0.5, size=n) > 0).astype(int)
    df["_barrier_ret"] = np.where(df["Target"] == 1, 0.015, -0.008).astype(np.float32)
    df["_sample_weight"] = np.ones(n, dtype=np.float32)

    tr_idx = np.arange(0, 180)
    va_idx = np.arange(190, 260)
    model, scaler, val_orig, val_probs, info = train_seqnet_fold(
        df,
        ["f1", "f2", "f3", "f4"],
        tr_idx,
        va_idx,
        seq_len=16,
        hidden_dim=24,
        epochs=3,
        batch_size=32,
        max_threads=2,
    )
    assert len(val_orig) == len(va_idx)
    assert len(val_probs) == len(va_idx)
    assert np.all((val_probs >= 0.0) & (val_probs <= 1.0))
    assert info["epochs_ran"] >= 1

    onnx_path = str(tmp_path / "seqnet_test.onnx")
    manifest_path = str(tmp_path / "seqnet_test.json")
    manifest = export_seqnet_to_onnx(
        model,
        onnx_path=onnx_path,
        manifest_path=manifest_path,
        scaler_dict=scaler.to_dict(),
        feature_cols=["f1", "f2", "f3", "f4"],
        symbol_to_id={"XAU/USD": 0},
        seq_len=16,
        timeframe="4h",
        validation_metrics={"roc_auc": 0.65},
    )
    assert len(manifest["artifact_sha256"]) == 64

    # Verifica paridade numérica PyTorch vs ONNX Runtime
    predictor = OnnxSeqNetPredictor(manifest_path, intra_op_threads=1)
    window_raw = df[["f1", "f2", "f3", "f4"]].iloc[200:216].to_numpy(dtype=np.float32)
    ort_out = predictor.predict_window(window_raw, asset_id=0, class_id=1)

    model.eval()
    x_sc = torch.from_numpy(scaler.transform(window_raw)[None, :, :])
    with torch.no_grad():
        logit_pt, q_pt, v_pt = model(x_sc, torch.tensor([0]), torch.tensor([1]))
        prob_pt = float(torch.sigmoid(logit_pt).item())
    assert abs(ort_out["prob_up"] - prob_pt) < 1e-4
    assert ort_out["vol_pred"] >= 0.0

    # Prova de guarda fail-closed SHA-256: corromper 1 byte no .onnx deve bloquear o carregamento
    with open(onnx_path, "ab") as f:
        f.write(b"\x00")
    with pytest.raises(ValueError, match="SHA-256"):
        OnnxSeqNetPredictor(manifest_path)
