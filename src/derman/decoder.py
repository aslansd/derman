from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from derman.preprocessing import (
    compute_mean_global_profile,
    load_mean_delta_global,
    normalize_gene_symbol,
)
from derman.schema import DecoderSpec, GeneShiftSummary, ResidualGeneShift


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x**3))))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ExpressionDecoder:
    """Stage 2 decoder turning CellGemma (+GENE / -GENE) ranks into continuous expression & LFC."""

    def __init__(
        self,
        spec: DecoderSpec,
        mean_delta_global: dict[str, float] | None = None,
        mlp_layers: list[tuple[np.ndarray, np.ndarray | None]] | None = None,
        activation: str = "relu",
        alpha: float = 1.45,
        decay_tau: float = 28.0,
    ) -> None:
        self.spec = spec
        self.mean_delta_global = mean_delta_global or {}
        self._mlp_layers = mlp_layers or []
        self._activation = activation.lower()
        self.alpha = float(alpha)
        self.decay_tau = float(decay_tau)

    @classmethod
    def analytic(
        cls,
        dataset_name: str = "analytic_default",
        mean_delta_global: dict[str, float] | None = None,
        alpha: float = 1.45,
        decay_tau: float = 28.0,
    ) -> ExpressionDecoder:
        """Calibrated rank-decay Stage 2 decoder requiring no dataset-specific weights."""
        deltas = mean_delta_global or {}
        spec = DecoderSpec(
            decoder_id=f"analytic-{dataset_name}",
            mode="analytic_rank_decay",
            dataset_name=dataset_name,
            n_mean_delta_genes=len(deltas),
        )
        return cls(
            spec=spec,
            mean_delta_global=deltas,
            alpha=alpha,
            decay_tau=decay_tau,
        )

    @classmethod
    def from_directory(cls, decoder_dir: Path) -> ExpressionDecoder:
        """Load official CellGemma decoder folder (config.json, model.safetensors, mean_delta_global.json)."""
        if not decoder_dir.exists():
            raise FileNotFoundError(f"Decoder directory not found: {decoder_dir}")

        mean_path = decoder_dir / "mean_delta_global.json"
        mean_deltas = load_mean_delta_global(mean_path) if mean_path.exists() else {}

        cfg_path = decoder_dir / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}

        weights_path = decoder_dir / "model.safetensors"
        mlp_layers: list[tuple[np.ndarray, np.ndarray | None]] = []
        mode: str = "analytic_rank_decay"
        sha = ""

        if weights_path.exists():
            try:
                from safetensors.numpy import load_file
            except ImportError as exc:
                raise ImportError(
                    'safetensors is required to load official ExpressionDecoder weights. '
                    'Install with: uv sync --extra gguf'
                ) from exc

            tensors = load_file(str(weights_path))
            sha = _sha256_file(weights_path)
            weight_keys = sorted(
                k for k, v in tensors.items() if k.endswith(".weight") and v.ndim == 2
            )
            for wk in weight_keys:
                bk = wk[: -len(".weight")] + ".bias"
                w = np.asarray(tensors[wk], dtype=np.float32)
                b = np.asarray(tensors[bk], dtype=np.float32) if bk in tensors else None
                mlp_layers.append((w, b))
            if mlp_layers:
                mode = "safetensors_mlp"

        spec = DecoderSpec(
            decoder_id=f"cellgemma-decoder-{decoder_dir.name}",
            mode=mode,  # type: ignore[arg-type]
            dataset_name=decoder_dir.name,
            local_dir=str(decoder_dir),
            n_mean_delta_genes=len(mean_deltas),
            sha256=sha,
        )
        return cls(
            spec=spec,
            mean_delta_global=mean_deltas,
            mlp_layers=mlp_layers,
            activation=str(cfg.get("activation", "relu")),
        )

    def _mlp_scalar_magnitude(self, rank_norm: float, sign: float, base_expr: float, mg_expr: float) -> float | None:
        """Run loaded safetensors MLP when its input dimension matches per-gene features."""
        if not self._mlp_layers:
            return None
        in_dim = int(self._mlp_layers[0][0].shape[1])
        feature_pool = np.array(
            [rank_norm, sign, base_expr, mg_expr, 1.0 - rank_norm, mg_expr - base_expr],
            dtype=np.float32,
        )
        if in_dim > feature_pool.shape[0]:
            return None

        h = feature_pool[:in_dim]
        for idx, (w, b) in enumerate(self._mlp_layers):
            h = w @ h
            if b is not None:
                h = h + b
            if idx < len(self._mlp_layers) - 1:
                h = _gelu(h) if self._activation == "gelu" else np.maximum(h, 0.0)
        return float(h[0]) if h.size >= 1 else None

    def decode(
        self,
        baseline_expression: dict[str, float],
        residual_shifts: list[ResidualGeneShift],
        top_k_summary: int = 12,
    ) -> tuple[
        dict[str, float],
        dict[str, float],
        list[GeneShiftSummary],
        list[GeneShiftSummary],
        float,
    ]:
        """Decode ranked +GENE/-GENE tokens into continuous expression, LFC, and top shift tables."""
        norm_base = {normalize_gene_symbol(k): float(v) for k, v in baseline_expression.items()}
        mean_global = compute_mean_global_profile(norm_base, self.mean_delta_global)

        shift_map = {s.gene: s for s in residual_shifts}
        all_genes = sorted(set(norm_base.keys()) | set(mean_global.keys()) | set(shift_map.keys()))
        n_total = max(1, len(residual_shifts))

        predicted: dict[str, float] = {}
        lfc_map: dict[str, float] = {}
        summaries: list[GeneShiftSummary] = []
        residual_sq_sum = 0.0

        for gene in all_genes:
            base_v = norm_base.get(gene, 0.0)
            mg_v = mean_global.get(gene, base_v)
            shift = shift_map.get(gene)

            res_delta = 0.0
            res_rank: int | None = None
            if shift is not None:
                res_rank = shift.rank
                sign = 1.0 if shift.direction == "up" else -1.0
                rank_norm = (shift.rank - 1) / max(1, n_total - 1) if n_total > 1 else 0.0

                mlp_out = self._mlp_scalar_magnitude(rank_norm, sign, base_v, mg_v)
                if mlp_out is not None and np.isfinite(mlp_out):
                    # Preserve sign consistency with Stage 1 +GENE / -GENE token
                    res_delta = sign * abs(mlp_out)
                else:
                    res_delta = sign * self.alpha * math.exp(-(shift.rank - 1) / self.decay_tau)

            pred_v = max(0.0, mg_v + res_delta)
            actual_res = pred_v - mg_v
            delta_vs_base = pred_v - base_v
            # Convert natural-log1p shift into standard log2 fold-change on linear count scale
            lin_base = math.expm1(max(0.0, base_v)) + 0.1
            lin_pred = math.expm1(max(0.0, pred_v)) + 0.1
            log2_fc = math.log2(lin_pred / lin_base)

            residual_sq_sum += actual_res * actual_res
            predicted[gene] = round(pred_v, 6)
            lfc_map[gene] = round(log2_fc, 4)

            if shift is not None or abs(delta_vs_base) > 1e-4:
                summaries.append(
                    GeneShiftSummary(
                        gene=gene,
                        baseline_expr=round(base_v, 4),
                        mean_global_expr=round(mg_v, 4),
                        predicted_expr=round(pred_v, 4),
                        delta_vs_baseline=round(delta_vs_base, 4),
                        residual_vs_mean_global=round(actual_res, 4),
                        log2_fc=round(log2_fc, 4),
                        residual_rank=res_rank,
                    )
                )

        top_up = sorted(
            [s for s in summaries if s.delta_vs_baseline > 0.0],
            key=lambda s: (-s.log2_fc, s.gene),
        )[:top_k_summary]
        top_down = sorted(
            [s for s in summaries if s.delta_vs_baseline < 0.0],
            key=lambda s: (s.log2_fc, s.gene),
        )[:top_k_summary]
        residual_l2 = round(math.sqrt(residual_sq_sum), 4)

        return predicted, lfc_map, top_up, top_down, residual_l2