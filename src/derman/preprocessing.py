from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np

from derman.schema import CellProfile

DEFAULT_TOP_N_GENES = 1000


def normalize_gene_symbol(symbol: str) -> str:
    """Normalize gene symbol to uppercase HGNC format expected by CellGemma."""
    return symbol.strip().upper()


def rank_expressed_genes(
    expression: dict[str, float],
    top_n: int = DEFAULT_TOP_N_GENES,
) -> list[str]:
    """Return up to top_n genes with expression > 0, ranked descending (tie-broken deterministically)."""
    positive = [
        (normalize_gene_symbol(g), float(v))
        for g, v in expression.items()
        if float(v) > 0.0 and g.strip()
    ]
    positive.sort(key=lambda pair: (-pair[1], pair[0]))
    return [g for g, _v in positive[:top_n]]


def pseudobulk_and_log1p(
    counts: np.ndarray,
    gene_names: list[str],
    cell_id: str,
    cell_type: str,
    tissue: str = "unknown",
    role: Literal["target", "bystander", "control"] = "target",
    protein_coding_genes: set[str] | None = None,
    target_sum: float = 1e4,
    top_n: int = DEFAULT_TOP_N_GENES,
    already_log1p: bool = False,
) -> CellProfile:
    """Pseudobulk a 1D or 2D (cells x genes) count matrix into a CellGemma CellProfile."""
    arr = np.asarray(counts, dtype=np.float64)
    if arr.ndim == 1:
        n_cells = 1
        pooled = arr.copy()
    elif arr.ndim == 2:
        n_cells = int(arr.shape[0])
        if n_cells == 0:
            raise ValueError("Cannot pseudobulk an empty cell matrix.")
        pooled = np.mean(arr, axis=0) if already_log1p else np.sum(arr, axis=0)
    else:
        raise ValueError(f"Expected 1D or 2D count array, got shape {arr.shape}")

    if pooled.shape[0] != len(gene_names):
        raise ValueError(
            f"Gene count mismatch: array has {pooled.shape[0]} cols vs {len(gene_names)} names."
        )

    norm_names = [normalize_gene_symbol(g) for g in gene_names]
    if protein_coding_genes is not None:
        allow = {normalize_gene_symbol(g) for g in protein_coding_genes}
        mask = np.array([g in allow for g in norm_names], dtype=bool)
        pooled = pooled[mask]
        norm_names = [g for g, keep in zip(norm_names, mask, strict=True) if keep]

    pooled = np.maximum(pooled, 0.0)
    if not already_log1p:
        total = float(np.sum(pooled))
        if total > 0.0:
            pooled = (pooled / total) * target_sum
        pooled = np.log1p(pooled)

    expr: dict[str, float] = {}
    for g, val in zip(norm_names, pooled, strict=True):
        if g in expr:
            expr[g] = max(expr[g], round(float(val), 6))
        else:
            expr[g] = round(float(val), 6)

    top_genes = rank_expressed_genes(expr, top_n=top_n)
    return CellProfile(
        cell_id=cell_id,
        cell_type=cell_type,
        tissue=tissue,
        role=role,
        n_cells_pseudobulked=n_cells,
        expression=expr,
        top_genes=top_genes,
    )


def compute_mean_global_profile(
    baseline_expression: dict[str, float],
    mean_delta_global: dict[str, float],
) -> dict[str, float]:
    """Compute max(0, control + mean_delta_global) matching CellGemma's official input rule."""
    all_genes = set(baseline_expression.keys()) | set(mean_delta_global.keys())
    out: dict[str, float] = {}
    for g in all_genes:
        key = normalize_gene_symbol(g)
        base_v = float(baseline_expression.get(g, baseline_expression.get(key, 0.0)))
        delta_v = float(mean_delta_global.get(g, mean_delta_global.get(key, 0.0)))
        val = max(0.0, base_v + delta_v)
        if val > 0.0 or key in baseline_expression:
            out[key] = round(val, 6)
    return out


def load_mean_delta_global(path: Path) -> dict[str, float]:
    """Load official CellGemma mean_delta_global.json into normalized HGNC -> float dict."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(raw).__name__}")
    return {normalize_gene_symbol(k): float(v) for k, v in raw.items()}


def load_cell_profile_json(path: Path) -> CellProfile:
    """Load a CellProfile JSON file and refresh its top_genes ranking if empty."""
    prof = CellProfile.model_validate_json(path.read_text(encoding="utf-8"))
    norm_expr = {normalize_gene_symbol(k): float(v) for k, v in prof.expression.items()}
    top_genes = prof.top_genes or rank_expressed_genes(norm_expr)
    return prof.model_copy(update={"expression": norm_expr, "top_genes": top_genes})


def build_demo_profiles() -> dict[str, CellProfile]:
    """Built-in realistic target (antigen-low thyroid tumor) & healthy bystander profiles."""
    shared_housekeeping = {
        "ACTB": 4.85,
        "GAPDH": 4.72,
        "RPL13A": 4.55,
        "EEF1A1": 4.48,
        "B2M": 3.40,
        "HLA-A": 2.95,
        "HLA-B": 2.85,
        "HSP90AA1": 3.20,
        "HSPA5": 2.15,
        "DDIT3": 0.45,
        "ATF4": 1.15,
        "CDKN1A": 0.90,
        "TP53": 1.40,
        "NFE2L2": 1.10,
        "HMOX1": 0.60,
        "TXNRD1": 0.95,
        "SOD2": 1.25,
        "BCL2": 1.35,
        "BAX": 1.05,
        "CASP3": 0.85,
        "STAT1": 1.20,
        "IRF1": 0.95,
        "CXCL10": 0.35,
        "TAP1": 1.30,
        "PSMB8": 1.25,
    }

    tumor_expr = {
        **shared_housekeeping,
        "GPNMB": 0.28,  # Antigen-low resistant thyroid carcinoma
        "MITF": 0.65,
        "TFEB": 0.80,
        "MYC": 3.95,
        "CCND1": 3.55,
        "MKI67": 3.40,
        "CDK4": 2.80,
        "EGFR": 2.90,
        "BRAF": 2.65,
        "VEGFA": 2.45,
        "TG": 1.75,
        "PAX8": 2.30,
        "TPO": 1.10,
        "ABCB1": 2.10,  # Efflux resistance signature
        "VIM": 2.75,
        "CD274": 1.30,
    }

    bystander_expr = {
        **shared_housekeeping,
        "GPNMB": 0.42,  # Healthy melanocyte/macrophage-adjacent tissue guardrail
        "MITF": 1.25,
        "TFEB": 0.95,
        "MYC": 0.95,
        "CCND1": 1.10,
        "MKI67": 0.25,
        "EPCAM": 3.10,
        "KRT8": 3.35,
        "KRT18": 3.25,
        "MYH7": 2.20,  # Cardiac/stromal off-target sensitivity marker
        "TNNT2": 1.65,
        "ALB": 1.40,
        "CYP3A4": 1.20,
        "MLANA": 2.15,
        "TYR": 1.95,
    }

    return {
        "thyroid_tumor_low_gpnmb": CellProfile(
            cell_id="demo-thyroid-tumor-low-gpnmb",
            cell_type="Anaplastic Thyroid Carcinoma (GPNMB-low)",
            tissue="thyroid",
            role="target",
            n_cells_pseudobulked=250,
            expression=tumor_expr,
            top_genes=rank_expressed_genes(tumor_expr),
        ),
        "healthy_bystander_epithelium": CellProfile(
            cell_id="demo-healthy-bystander",
            cell_type="Healthy Thyroid & Melanocytic Bystander",
            tissue="thyroid_adjacent",
            role="bystander",
            n_cells_pseudobulked=250,
            expression=bystander_expr,
            top_genes=rank_expressed_genes(bystander_expr),
        ),
    }