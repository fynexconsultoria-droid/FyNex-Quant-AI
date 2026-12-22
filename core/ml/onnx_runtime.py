"""
Exportação & Inferência Leve via ONNX Runtime (FyNex Quant AI — Fase 4)
=======================================================================
Permite rodar a rede neural `FyNex-SeqNet` em produção SEM importar `torch`
(economizando ~500 MB de RAM no notebook), com:
- Verificação obrigatória de integridade SHA-256 do arquivo `.onnx` (fail-closed)
- Manifesto JSON atômico contendo `feature_cols`, `scaler`, `symbol_to_id` e `seq_len`
- Inferência em < 2 ms usando `onnxruntime.InferenceSession` (CPU, <= 2 threads)
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from core.infra.utils import utc_now_str


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(data: Dict[str, Any], target_path: str) -> None:
    directory = os.path.dirname(os.path.abspath(target_path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=directory, prefix=".onnx_meta_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def export_seqnet_to_onnx(
    model: Any,
    *,
    onnx_path: str,
    manifest_path: str,
    scaler_dict: Dict[str, List[float]],
    feature_cols: Sequence[str],
    symbol_to_id: Dict[str, int],
    seq_len: int,
    timeframe: str = "4h",
    validation_metrics: Optional[Dict[str, Any]] = None,
    version: int = 1,
) -> Dict[str, Any]:
    """
    Exporta `FyNexSeqNet` para `.onnx` de forma atômica, calcula SHA-256 e grava o manifesto JSON.
    (Importa `torch` apenas em tempo de exportação/treino.)
    """
    import torch

    os.makedirs(os.path.dirname(os.path.abspath(onnx_path)) or ".", exist_ok=True)
    model_eval = model.cpu().eval()
    n_feat = len(feature_cols)

    dummy_x = torch.zeros((1, int(seq_len), n_feat), dtype=torch.float32)
    dummy_a = torch.zeros((1,), dtype=torch.long)
    dummy_c = torch.zeros((1,), dtype=torch.long)

    tmp_onnx = f"{onnx_path}.tmp"
    try:
        import warnings

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"torch\.onnx")
            warnings.filterwarnings("ignore", message=".*legacy TorchScript-based ONNX export.*", category=DeprecationWarning)
            warnings.filterwarnings("ignore", message=".*Constant folding.*", category=UserWarning)
            try:
                torch.onnx.export(
                    model_eval,
                    (dummy_x, dummy_a, dummy_c),
                    tmp_onnx,
                    input_names=["x_seq", "asset_id", "class_id"],
                    output_names=["logit_dir", "quantiles", "vol_pred"],
                    dynamic_axes={
                        "x_seq": {0: "batch"},
                        "asset_id": {0: "batch"},
                        "class_id": {0: "batch"},
                        "logit_dir": {0: "batch"},
                        "quantiles": {0: "batch"},
                        "vol_pred": {0: "batch"},
                    },
                    opset_version=17,
                    dynamo=False,
                )
            except TypeError:
                torch.onnx.export(
                    model_eval,
                    (dummy_x, dummy_a, dummy_c),
                    tmp_onnx,
                    input_names=["x_seq", "asset_id", "class_id"],
                    output_names=["logit_dir", "quantiles", "vol_pred"],
                    dynamic_axes={
                        "x_seq": {0: "batch"},
                        "asset_id": {0: "batch"},
                        "class_id": {0: "batch"},
                        "logit_dir": {0: "batch"},
                        "quantiles": {0: "batch"},
                        "vol_pred": {0: "batch"},
                    },
                    opset_version=17,
                )
        os.replace(tmp_onnx, onnx_path)
    except Exception:
        if os.path.exists(tmp_onnx):
            try:
                os.remove(tmp_onnx)
            except OSError:
                pass
        raise

    sha = file_sha256(onnx_path)
    manifest: Dict[str, Any] = {
        "architecture": "fynex_seqnet_tcn",
        "version": int(version),
        "timeframe": str(timeframe),
        "seq_len": int(seq_len),
        "feature_cols": list(feature_cols),
        "scaler": scaler_dict,
        "symbol_to_id": dict(symbol_to_id),
        "onnx_file": os.path.basename(onnx_path),
        "artifact_sha256": sha,
        "validation": validation_metrics or {},
        "exported_at": utc_now_str(),
    }
    _atomic_write_json(manifest, manifest_path)
    return manifest


class OnnxSeqNetPredictor:
    """
    Preditor de produção 100% livre de PyTorch (usa apenas `onnxruntime` + `numpy`).
    Valida SHA-256 do `.onnx` antes de abrir a sessão (fail-closed).
    """

    def __init__(self, manifest_path: str, *, intra_op_threads: int = 2):
        if not os.path.exists(manifest_path):
            raise FileNotFoundError(f"Manifesto ONNX não encontrado: {manifest_path}")
        with open(manifest_path, "r", encoding="utf-8") as f:
            self.manifest: Dict[str, Any] = json.load(f)

        expected_sha = str(self.manifest.get("artifact_sha256") or "").strip()
        if not expected_sha:
            raise ValueError("Manifesto ONNX sem artifact_sha256 — carregamento bloqueado (fail-closed).")

        onnx_name = os.path.basename(str(self.manifest.get("onnx_file") or ""))
        onnx_path = os.path.join(os.path.dirname(os.path.abspath(manifest_path)), onnx_name)
        if not onnx_name or not os.path.exists(onnx_path):
            raise FileNotFoundError(f"Artefato ONNX não encontrado: {onnx_path}")

        actual_sha = file_sha256(onnx_path)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Integridade SHA-256 violada no modelo ONNX '{onnx_path}' — carregamento bloqueado."
            )

        import onnxruntime as ort  # type: ignore

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(intra_op_threads))
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])

        self.feature_cols: List[str] = list(self.manifest["feature_cols"])
        self.seq_len: int = int(self.manifest["seq_len"])
        self.symbol_to_id: Dict[str, int] = {str(k): int(v) for k, v in (self.manifest.get("symbol_to_id") or {}).items()}
        sc = self.manifest["scaler"]
        self._lows = np.asarray(sc["lows"], dtype=np.float32)
        self._highs = np.asarray(sc["highs"], dtype=np.float32)
        self._medians = np.asarray(sc["medians"], dtype=np.float32)
        self._scales = np.asarray(sc["scales"], dtype=np.float32)

    def _scale(self, x_raw: np.ndarray) -> np.ndarray:
        arr = np.asarray(x_raw, dtype=np.float32)
        arr = np.where(np.isfinite(arr), arr, self._medians)
        clipped = np.clip(arr, self._lows, self._highs)
        scaled = (clipped - self._medians) / self._scales
        return np.clip(scaled, -8.0, 8.0).astype(np.float32)

    def predict_window(
        self,
        window_raw: np.ndarray,
        *,
        asset_id: int = 0,
        class_id: int = 0,
    ) -> Dict[str, float]:
        """
        Recebe `window_raw` com shape `(seq_len, n_features)` em escala original
        e retorna `prob_up`, `q10`, `q50`, `q90` e `vol_pred`.
        """
        arr = np.asarray(window_raw, dtype=np.float32)
        if arr.shape != (self.seq_len, len(self.feature_cols)):
            raise ValueError(
                f"Shape inválido para SeqNet: esperado {(self.seq_len, len(self.feature_cols))}, recebido {arr.shape}"
            )
        x_in = self._scale(arr)[None, :, :]
        a_in = np.asarray([int(asset_id)], dtype=np.int64)
        c_in = np.asarray([int(class_id)], dtype=np.int64)

        logit_dir, quantiles, vol_pred = self.session.run(
            None,
            {"x_seq": x_in, "asset_id": a_in, "class_id": c_in},
        )
        logit_val = float(np.asarray(logit_dir).reshape(-1)[0])
        prob_up = float(1.0 / (1.0 + np.exp(-np.clip(logit_val, -20.0, 20.0))))
        q_arr = np.asarray(quantiles).reshape(-1)
        vol_val = float(np.asarray(vol_pred).reshape(-1)[0])
        return {
            "prob_up": round(prob_up, 6),
            "logit_dir": round(logit_val, 6),
            "q10": round(float(q_arr[0]), 6),
            "q50": round(float(q_arr[1]), 6),
            "q90": round(float(q_arr[2]), 6),
            "vol_pred": round(vol_val, 6),
        }
