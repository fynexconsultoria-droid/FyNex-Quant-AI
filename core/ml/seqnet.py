"""
Rede Neural Sequencial Causal — FyNex-SeqNet (FyNex Quant AI — Fase 4)
======================================================================
Arquitetura compacta (~50k–120k parâmetros) projetada para treino em CPU
de notebook (float32, <= 3 threads, baixo pico de RAM via janelamento sob demanda):

1. Backbone TCN estritamente causal (3 blocos dilatados d=1,2,4 com padding apenas à esquerda).
2. Embeddings aprendidos para `asset_id` e `asset_class_id`.
3. Saída Multi-Tarefa (3 cabeças):
   - Cabeça 1: logit direcional P(TP antes do SL)
   - Cabeça 2: retorno esperado nos quantis [10%, 50%, 90%] (Pinball Loss)
   - Cabeça 3: volatilidade futura absoluta |barrier_ret| (SmoothL1Loss)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from core.ml.models import configure_training_resources


class CausalConv1dBlock(nn.Module):
    """Bloco TCN residual estritamente causal (padding somente à esquerda)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.25):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.drop = nn.Dropout(dropout)
        self.residual = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        h = F.pad(x, (self.pad, 0))
        h = self.drop(F.gelu(self.bn1(self.conv1(h))))
        h = F.pad(h, (self.pad, 0))
        h = self.drop(F.gelu(self.bn2(self.conv2(h))))
        return F.gelu(h + self.residual(x))


class FyNexSeqNet(nn.Module):
    """
    TCN causal + embeddings de ativo/classe + 3 cabeças multi-tarefa.
    Compatível com exportação estática para ONNX.
    """

    def __init__(
        self,
        n_features: int,
        *,
        hidden_dim: int = 48,
        num_assets: int = 64,
        num_classes: int = 8,
        asset_emb_dim: int = 8,
        class_emb_dim: int = 4,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.n_features = int(n_features)
        self.hidden_dim = int(hidden_dim)

        self.tcn = nn.Sequential(
            CausalConv1dBlock(n_features, hidden_dim, kernel_size=3, dilation=1, dropout=dropout),
            CausalConv1dBlock(hidden_dim, hidden_dim, kernel_size=3, dilation=2, dropout=dropout),
            CausalConv1dBlock(hidden_dim, hidden_dim, kernel_size=3, dilation=4, dropout=dropout),
        )
        self.asset_emb = nn.Embedding(max(2, int(num_assets)), asset_emb_dim)
        self.class_emb = nn.Embedding(max(2, int(num_classes)), class_emb_dim)

        head_in = hidden_dim * 2 + asset_emb_dim + class_emb_dim
        self.shared_fc = nn.Sequential(
            nn.Linear(head_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head_dir = nn.Linear(hidden_dim, 1)
        self.head_quantiles = nn.Linear(hidden_dim, 3)  # q10, q50, q90
        self.head_vol = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        x_seq: torch.Tensor,
        asset_id: torch.Tensor,
        class_id: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x_seq: (B, T, F) -> (B, F, T)
        h = self.tcn(x_seq.transpose(1, 2))
        last_step = h[:, :, -1]
        mean_pool = h.mean(dim=2)
        a_e = self.asset_emb(asset_id.clamp(0, self.asset_emb.num_embeddings - 1))
        c_e = self.class_emb(class_id.clamp(0, self.class_emb.num_embeddings - 1))
        fused = self.shared_fc(torch.cat([last_step, mean_pool, a_e, c_e], dim=1))

        logit_dir = self.head_dir(fused).squeeze(-1)
        quantiles = self.head_quantiles(fused)
        vol_pred = F.softplus(self.head_vol(fused).squeeze(-1))
        return logit_dir, quantiles, vol_pred


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


@dataclass
class CausalSeqScaler:
    """Normalizador 100% causal serializável em JSON (winsor + mediana/IQR)."""

    lows: np.ndarray
    highs: np.ndarray
    medians: np.ndarray
    scales: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray, low_q: float = 0.005, high_q: float = 0.995) -> "CausalSeqScaler":
        arr = np.asarray(X, dtype=np.float32)
        arr = np.where(np.isfinite(arr), arr, np.nan)
        med = np.nanmedian(arr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)
        filled = np.where(np.isnan(arr), med, arr)
        lows = np.quantile(filled, low_q, axis=0).astype(np.float32)
        highs = np.maximum(np.quantile(filled, high_q, axis=0).astype(np.float32), lows)
        clipped = np.clip(filled, lows, highs)
        q25 = np.quantile(clipped, 0.25, axis=0)
        q75 = np.quantile(clipped, 0.75, axis=0)
        iqr = (q75 - q25).astype(np.float32)
        std = np.std(clipped, axis=0).astype(np.float32)
        scales = np.where(iqr > 1e-6, iqr, np.where(std > 1e-6, std, 1.0)).astype(np.float32)
        return cls(lows=lows, highs=highs, medians=med, scales=scales)

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        arr = np.where(np.isfinite(arr), arr, self.medians)
        clipped = np.clip(arr, self.lows, self.highs)
        scaled = (clipped - self.medians) / self.scales
        return np.clip(scaled, -8.0, 8.0).astype(np.float32)

    def to_dict(self) -> Dict[str, List[float]]:
        return {
            "lows": self.lows.tolist(),
            "highs": self.highs.tolist(),
            "medians": self.medians.tolist(),
            "scales": self.scales.tolist(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, List[float]]) -> "CausalSeqScaler":
        return cls(
            lows=np.asarray(data["lows"], dtype=np.float32),
            highs=np.asarray(data["highs"], dtype=np.float32),
            medians=np.asarray(data["medians"], dtype=np.float32),
            scales=np.asarray(data["scales"], dtype=np.float32),
        )


class LazySequenceDataset(Dataset):
    """
    Dataset de janelas sequenciais sob demanda (zero explosão de RAM!):
    mantém apenas uma matriz 2D `float32` por ativo e fatia `(end - seq_len + 1 : end + 1)`
    em tempo de batch.
    """

    def __init__(
        self,
        asset_arrays: Dict[int, np.ndarray],
        index_table: np.ndarray,  # shape (N, 2): [asset_id, local_end_idx]
        class_ids: np.ndarray,
        targets: np.ndarray,
        barrier_rets: np.ndarray,
        sample_weights: np.ndarray,
        seq_len: int = 32,
    ):
        self.asset_arrays = asset_arrays
        self.index_table = index_table
        self.class_ids = class_ids.astype(np.int64)
        self.targets = targets.astype(np.float32)
        self.barrier_rets = barrier_rets.astype(np.float32)
        self.sample_weights = sample_weights.astype(np.float32)
        self.seq_len = int(seq_len)

    def __len__(self) -> int:
        return int(len(self.index_table))

    def __getitem__(self, idx: int):
        aid = int(self.index_table[idx, 0])
        end_i = int(self.index_table[idx, 1])
        arr = self.asset_arrays[aid]
        seq = arr[end_i - self.seq_len + 1 : end_i + 1]
        return (
            torch.from_numpy(seq.copy()),
            torch.tensor(aid, dtype=torch.long),
            torch.tensor(self.class_ids[idx], dtype=torch.long),
            torch.tensor(self.targets[idx], dtype=torch.float32),
            torch.tensor(self.barrier_rets[idx], dtype=torch.float32),
            torch.tensor(self.sample_weights[idx], dtype=torch.float32),
        )


def build_sequence_index(
    df: pd.DataFrame,
    num_feature_cols: Sequence[str],
    *,
    seq_len: int = 32,
    scaler: Optional[CausalSeqScaler] = None,
) -> Tuple[Dict[int, np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, CausalSeqScaler]:
    """
    Constrói estruturas indexadas por ativo (preservando `orig_row_idx` do DataFrame global)
    sem materializar tensores 3D em RAM.
    """
    X_raw = df[list(num_feature_cols)].to_numpy(dtype=np.float32)
    sc = scaler if scaler is not None else CausalSeqScaler.fit(X_raw)
    X_scaled = sc.transform(X_raw)

    aids = df["asset_id"].to_numpy(dtype=np.int64) if "asset_id" in df.columns else np.zeros(len(df), dtype=np.int64)
    cids = df["asset_class_id"].to_numpy(dtype=np.int64) if "asset_class_id" in df.columns else np.zeros(len(df), dtype=np.int64)
    y = df["Target"].to_numpy(dtype=np.float32) if "Target" in df.columns else np.zeros(len(df), dtype=np.float32)
    brets = (
        df["_barrier_ret"].fillna(0.0).to_numpy(dtype=np.float32)
        if "_barrier_ret" in df.columns
        else np.where(y > 0.5, 0.01, -0.006).astype(np.float32)
    )
    weights = (
        df["_sample_weight"].fillna(1.0).to_numpy(dtype=np.float32)
        if "_sample_weight" in df.columns
        else np.ones(len(df), dtype=np.float32)
    )

    asset_arrays: Dict[int, np.ndarray] = {}
    idx_rows: List[Tuple[int, int]] = []
    orig_rows: List[int] = []

    for aid in np.unique(aids):
        aid_i = int(aid)
        pos = np.where(aids == aid_i)[0]
        asset_arrays[aid_i] = X_scaled[pos]
        if len(pos) < seq_len:
            continue
        for local_end in range(seq_len - 1, len(pos)):
            idx_rows.append((aid_i, local_end))
            orig_rows.append(int(pos[local_end]))

    if not idx_rows:
        empty_idx = np.zeros((0, 2), dtype=np.int64)
        empty_f = np.zeros(0, dtype=np.float32)
        return asset_arrays, empty_idx, np.zeros(0, dtype=np.int64), empty_f, empty_f, empty_f, np.zeros(0, dtype=np.int64), sc

    orig_arr = np.asarray(orig_rows, dtype=np.int64)
    # Ordena de volta pela posição cronológica original no DataFrame global
    order = np.argsort(orig_arr)
    orig_arr = orig_arr[order]
    index_table = np.asarray(idx_rows, dtype=np.int64)[order]

    return (
        asset_arrays,
        index_table,
        cids[orig_arr],
        y[orig_arr],
        brets[orig_arr],
        weights[orig_arr],
        orig_arr,
        sc,
    )


def _pinball_loss(preds: torch.Tensor, target: torch.Tensor, quantiles: Tuple[float, ...] = (0.1, 0.5, 0.9)) -> torch.Tensor:
    losses = []
    for i, q in enumerate(quantiles):
        err = target - preds[:, i]
        losses.append(torch.maximum(q * err, (q - 1.0) * err).mean())
    return sum(losses) / float(len(losses))


def train_seqnet_fold(
    df_all: pd.DataFrame,
    num_feature_cols: Sequence[str],
    train_orig_idx: np.ndarray,
    val_orig_idx: np.ndarray,
    *,
    seq_len: int = 32,
    hidden_dim: int = 48,
    epochs: int = 12,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-2,
    patience: int = 3,
    max_threads: int = 3,
    seed: int = 42,
) -> Tuple[FyNexSeqNet, CausalSeqScaler, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Treina um fold da `FyNexSeqNet` aprendendo o `CausalSeqScaler` EXCLUSIVAMENTE em `train_orig_idx`,
    usando early stopping na log-loss de validação e retornando `(model, scaler, val_orig_used, val_probs, info)`.
    """
    configure_training_resources(max_threads=max_threads)
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Fit do scaler 100% causal somente no treino
    X_tr_raw = df_all.iloc[train_orig_idx][list(num_feature_cols)].to_numpy(dtype=np.float32)
    scaler = CausalSeqScaler.fit(X_tr_raw)

    asset_arrays, index_table, cids, y_all, brets, weights, orig_arr, _ = build_sequence_index(
        df_all, num_feature_cols, seq_len=seq_len, scaler=scaler
    )

    tr_set = set(int(i) for i in train_orig_idx)
    va_set = set(int(i) for i in val_orig_idx)
    tr_mask = np.array([int(o) in tr_set for o in orig_arr], dtype=bool)
    va_mask = np.array([int(o) in va_set for o in orig_arr], dtype=bool)

    tr_ds = LazySequenceDataset(
        asset_arrays, index_table[tr_mask], cids[tr_mask], y_all[tr_mask], brets[tr_mask], weights[tr_mask], seq_len=seq_len
    )
    va_ds = LazySequenceDataset(
        asset_arrays, index_table[va_mask], cids[va_mask], y_all[va_mask], brets[va_mask], weights[va_mask], seq_len=seq_len
    )

    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    va_loader = DataLoader(va_ds, batch_size=batch_size * 2, shuffle=False, drop_last=False)

    max_aid = max(asset_arrays.keys(), default=0) + 2
    model = FyNexSeqNet(
        n_features=len(num_feature_cols),
        hidden_dim=hidden_dim,
        num_assets=max(64, max_aid),
        num_classes=8,
        dropout=0.25,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_probs = np.full(len(va_ds), 0.5, dtype=np.float32)
    no_improve = 0
    epochs_ran = 0

    for ep in range(1, max(1, epochs) + 1):
        epochs_ran = ep
        model.train()
        for xb, ab, cb, yb, rb, wb in tr_loader:
            optimizer.zero_grad(set_to_none=True)
            logit_dir, q_pred, vol_pred = model(xb, ab, cb)
            bce = F.binary_cross_entropy_with_logits(logit_dir, yb, reduction="none")
            loss_dir = (bce * wb).mean()
            loss_q = _pinball_loss(q_pred, rb)
            loss_v = F.smooth_l1_loss(vol_pred, torch.abs(rb))
            loss = loss_dir + 0.25 * loss_q + 0.15 * loss_v
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        val_probs_list: List[np.ndarray] = []
        val_losses: List[float] = []
        with torch.no_grad():
            for xb, ab, cb, yb, _, _ in va_loader:
                logit_dir, _, _ = model(xb, ab, cb)
                v_bce = F.binary_cross_entropy_with_logits(logit_dir, yb).item()
                val_losses.append(float(v_bce) * len(yb))
                val_probs_list.append(torch.sigmoid(logit_dir).cpu().numpy())

        val_loss = float(sum(val_losses) / max(1, len(va_ds)))
        cur_probs = np.concatenate(val_probs_list).astype(np.float32) if val_probs_list else np.zeros(0, dtype=np.float32)
        if val_loss + 1e-4 < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_probs = cur_probs
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    info = {
        "params": count_parameters(model),
        "epochs_ran": epochs_ran,
        "best_val_bce": round(best_val_loss, 5),
        "train_windows": len(tr_ds),
        "val_windows": len(va_ds),
    }
    return model, scaler, orig_arr[va_mask], best_probs, info
