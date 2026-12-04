from __future__ import annotations

import hashlib
import math
from pathlib import Path

import daftar
import numpy as np

from derman.backend import CellGemmaBackend
from derman.decoder import ExpressionDecoder
from derman.engine import PerturbationEngine
from derman.preprocessing import compute_mean_global_profile, rank_expressed_genes
from derman.regulons import evaluate_regulon_consistency
from derman.schema import (
    CalibrationAuditReport,
    CellProfile,
    DropoutSensitivityAudit,
    MeanShiftGainAudit,
    PerturbationItem,
    PerturbationKind,
    PerturbationPrediction,
    PerturbationSpec,
    RegulonEdge,
    ShortcutAblationAudit,
)


def signed_topk_jaccard(
    pred_a: PerturbationPrediction,
    pred_b: PerturbationPrediction,
    top_k: int = 25,
) -> float:
    """Signed +GENE/-GENE Jaccard similarity across top-K residual shifts."""
    set_a = {s.raw_token for s in pred_a.residual_shifts[:top_k]}
    set_b = {s.raw_token for s in pred_b.residual_shifts[:top_k]}
    union = set_a | set_b
    if not union:
        return 1.0
    return len(set_a & set_b) / len(union)


def lfc_cosine_similarity(
    lfc_a: dict[str, float],
    lfc_b: dict[str, float],
) -> float:
    """Cosine similarity between two continuous log2 fold-change dictionaries."""
    genes = sorted(set(lfc_a.keys()) | set(lfc_b.keys()))
    if not genes:
        return 0.0
    vec_a = np.array([float(lfc_a.get(g, 0.0)) for g in genes], dtype=np.float64)
    vec_b = np.array([float(lfc_b.get(g, 0.0)) for g in genes], dtype=np.float64)
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a < 1e-12 or norm_b < 1e-12:
        return 0.0
    return float(np.clip(np.dot(vec_a, vec_b) / (norm_a * norm_b), -1.0, 1.0))


def _combined_similarity(
    pred_a: PerturbationPrediction,
    pred_b: PerturbationPrediction,
    top_k: int = 25,
) -> tuple[float, float, float]:
    jac = signed_topk_jaccard(pred_a, pred_b, top_k=top_k)
    cos = lfc_cosine_similarity(pred_a.lfc_vs_baseline, pred_b.lfc_vs_baseline)
    combined = 0.5 * jac + 0.5 * max(0.0, cos)
    return jac, cos, combined


def _apply_gene_dropout(
    cell: CellProfile,
    dropout_rate: float,
    seed: int,
    protect_top_housekeeping: int = 4,
) -> CellProfile:
    """Simulate 10x single-cell technical dropout on non-housekeeping expressed genes."""
    rng = np.random.default_rng(seed)
    ranked = rank_expressed_genes(cell.expression)
    protected = set(ranked[:protect_top_housekeeping])
    candidates = [g for g in ranked if g not in protected]

    n_drop = min(max(1, round(len(candidates) * dropout_rate)), max(0, len(candidates) - 1))
    dropped = set(rng.choice(candidates, size=n_drop, replace=False).tolist()) if n_drop > 0 else set()

    new_expr = {g: (0.0 if g in dropped else v) for g, v in cell.expression.items()}
    return cell.model_copy(
        update={
            "cell_id": f"{cell.cell_id}-drop{seed}",
            "expression": new_expr,
            "top_genes": rank_expressed_genes(new_expr),
        }
    )


def _apply_rank_jitter(
    cell: CellProfile,
    sigma: float,
    seed: int,
) -> CellProfile:
    """Add tiny log1p noise to perturb near-tied gene ranks in the Source cell sentence."""
    rng = np.random.default_rng(seed)
    new_expr: dict[str, float] = {}
    for g, v in cell.expression.items():
        if v <= 0.0:
            new_expr[g] = 0.0
        else:
            perturbed = max(0.01, float(v) + float(rng.normal(0.0, sigma)))
            new_expr[g] = round(perturbed, 6)
    return cell.model_copy(
        update={
            "cell_id": f"{cell.cell_id}-jitter{seed}",
            "expression": new_expr,
            "top_genes": rank_expressed_genes(new_expr),
        }
    )


class CalibrationAuditor:
    """4-axis falsification & calibration auditor for virtual-cell perturbations."""

    def __init__(
        self,
        workspace_dir: Path,
        backend: CellGemmaBackend,
        decoder: ExpressionDecoder,
        regulons: list[RegulonEdge] | None = None,
    ) -> None:
        self.workspace_dir = workspace_dir
        self.backend = backend
        self.decoder = decoder
        self.regulons = regulons
        self._engine = PerturbationEngine(
            workspace_dir=workspace_dir,
            backend=backend,
            decoder=decoder,
        )

    def audit(
        self,
        cell: CellProfile,
        perturbation: PerturbationSpec,
        temperature: float = 0.7,
        max_new_tokens: int = 384,
        seed: int = 0,
        dropout_rate: float = 0.15,
        n_dropout_probes: int = 2,
        jitter_sigma: float = 0.05,
        top_k: int = 25,
        save: bool = True,
    ) -> CalibrationAuditReport:
        digest = hashlib.sha256(
            f"{self.backend.model_id}|{self.decoder.spec.decoder_id}|"
            f"{cell.cell_id}|{perturbation.label}|{temperature}|{seed}|"
            f"{dropout_rate}|{n_dropout_probes}|{jitter_sigma}".encode()
        ).hexdigest()[:10]
        audit_id = f"audit-{digest}"

        params = {
            "audit_id": audit_id,
            "backend_model": self.backend.model_id,
            "decoder_id": self.decoder.spec.decoder_id,
            "cell_id": cell.cell_id,
            "perturbation": perturbation.label,
            "temperature": temperature,
            "max_new_tokens": max_new_tokens,
            "seed": seed,
            "dropout_rate": dropout_rate,
            "n_dropout_probes": n_dropout_probes,
            "jitter_sigma": jitter_sigma,
        }

        with daftar.track("derman.audit.calibration", params=params, seed=seed) as run:
            # Baseline prediction
            base_pred = self._engine.predict(
                cell=cell,
                perturbation=perturbation,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                seed=seed,
                save=save,
            )

            # Axis 1: Mean-shift gain & DMSO vehicle contrast
            mean_global = compute_mean_global_profile(
                cell.expression, self.decoder.mean_delta_global
            )
            mean_shift_l2 = math.sqrt(
                sum(
                    (mean_global.get(g, 0.0) - cell.expression.get(g, 0.0)) ** 2
                    for g in set(cell.expression) | set(mean_global)
                )
            )
            res_l2 = base_pred.residual_gain_l2
            if res_l2 + mean_shift_l2 > 1e-9:
                non_trivial_frac = res_l2 / (res_l2 + mean_shift_l2)
            else:
                non_trivial_frac = 0.0

            vehicle_spec = PerturbationSpec(
                items=[
                    PerturbationItem(
                        kind=PerturbationKind.SMALL_MOLECULE,
                        name="DMSO",
                        smiles="CS(=O)C",
                        concentration="0.1%",
                    )
                ]
            )
            vehicle_pred = self._engine.predict(
                cell=cell,
                perturbation=vehicle_spec,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                seed=seed,
                save=False,
            )
            veh_jac = signed_topk_jaccard(base_pred, vehicle_pred, top_k=top_k)
            veh_contrast = 1.0 - veh_jac
            # Scale residual_l2 smoothly with tanh so empty predictions score 0
            mag_factor = math.tanh(res_l2 / 1.5)
            axis1_score = round(float(mag_factor * (0.45 * non_trivial_frac + 0.55 * veh_contrast)), 4)

            axis1 = MeanShiftGainAudit(
                baseline_residual_l2=round(res_l2, 4),
                mean_shift_l2=round(mean_shift_l2, 4),
                non_trivial_residual_fraction=round(non_trivial_frac, 4),
                vehicle_overlap_jaccard=round(veh_jac, 4),
                vehicle_contrast_score=round(veh_contrast, 4),
                score=axis1_score,
            )

            # Axis 2: SMILES-vs-Name shortcut ablation (for small molecules with SMILES)
            has_smiles = any(
                it.kind == PerturbationKind.SMALL_MOLECULE and bool(it.smiles)
                for it in perturbation.items
            )
            if has_smiles:
                smiles_only_spec = PerturbationSpec(
                    items=[
                        it.model_copy(update={"name": f"Compound_{idx + 1}"})
                        if it.kind == PerturbationKind.SMALL_MOLECULE and it.smiles
                        else it
                        for idx, it in enumerate(perturbation.items)
                    ],
                    condition_note=perturbation.condition_note,
                )
                name_only_spec = PerturbationSpec(
                    items=[
                        it.model_copy(update={"smiles": None})
                        if it.kind == PerturbationKind.SMALL_MOLECULE
                        else it
                        for it in perturbation.items
                    ],
                    condition_note=perturbation.condition_note,
                )
                pred_smiles_only = self._engine.predict(
                    cell=cell,
                    perturbation=smiles_only_spec,
                    temperature=temperature,
                    max_new_tokens=max_new_tokens,
                    seed=seed,
                    save=False,
                )
                pred_name_only = self._engine.predict(
                    cell=cell,
                    perturbation=name_only_spec,
                    temperature=temperature,
                    max_new_tokens=max_new_tokens,
                    seed=seed,
                    save=False,
                )

                s_jac, s_cos, s_ret = _combined_similarity(base_pred, pred_smiles_only, top_k=top_k)
                n_jac, n_cos, n_ret = _combined_similarity(base_pred, pred_name_only, top_k=top_k)
                risk_idx = max(0.0, n_ret - s_ret)

                if risk_idx >= 0.45 or s_ret < 0.25:
                    risk_level = "HIGH"
                elif risk_idx >= 0.20 or s_ret < 0.50:
                    risk_level = "MODERATE"
                else:
                    risk_level = "LOW"

                # Reward high SMILES retention and penalize pure name-memorization gap
                axis2_score = round(float(np.clip(s_ret * (1.0 - 0.5 * risk_idx), 0.0, 1.0)), 4)
                axis2 = ShortcutAblationAudit(
                    applicable=True,
                    smiles_only_jaccard=round(s_jac, 4),
                    smiles_only_cosine=round(s_cos, 4),
                    smiles_only_retention=round(s_ret, 4),
                    name_only_jaccard=round(n_jac, 4),
                    name_only_cosine=round(n_cos, 4),
                    name_only_retention=round(n_ret, 4),
                    shortcut_risk_index=round(risk_idx, 4),
                    risk_level=risk_level,  # type: ignore[arg-type]
                    score=axis2_score,
                )
            else:
                axis2 = ShortcutAblationAudit(
                    applicable=False,
                    shortcut_risk_index=0.0,
                    risk_level="N/A",
                    score=0.5,
                )

            # Axis 3: Single-cell dropout & near-tie rank jitter sensitivity
            drop_jacs: list[float] = []
            drop_coss: list[float] = []
            drop_stabs: list[float] = []
            for p_idx in range(max(1, n_dropout_probes)):
                dropped_cell = _apply_gene_dropout(
                    cell=cell,
                    dropout_rate=dropout_rate,
                    seed=seed + 101 + p_idx,
                )
                pred_drop = self._engine.predict(
                    cell=dropped_cell,
                    perturbation=perturbation,
                    temperature=temperature,
                    max_new_tokens=max_new_tokens,
                    seed=seed,
                    save=False,
                )
                dj, dc, ds = _combined_similarity(base_pred, pred_drop, top_k=top_k)
                drop_jacs.append(dj)
                drop_coss.append(dc)
                drop_stabs.append(ds)

            jitter_cell = _apply_rank_jitter(cell=cell, sigma=jitter_sigma, seed=seed + 503)
            pred_jitter = self._engine.predict(
                cell=jitter_cell,
                perturbation=perturbation,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                seed=seed,
                save=False,
            )
            jj, jc, js = _combined_similarity(base_pred, pred_jitter, top_k=top_k)

            mean_drop_stab = float(np.mean(drop_stabs))
            axis3_score = round(float(0.6 * mean_drop_stab + 0.4 * js), 4)
            axis3 = DropoutSensitivityAudit(
                dropout_rate=dropout_rate,
                n_dropout_probes=max(1, n_dropout_probes),
                jitter_sigma=jitter_sigma,
                dropout_jaccard=round(float(np.mean(drop_jacs)), 4),
                dropout_cosine=round(float(np.mean(drop_coss)), 4),
                dropout_stability=round(mean_drop_stab, 4),
                rank_jitter_jaccard=round(jj, 4),
                rank_jitter_cosine=round(jc, 4),
                rank_jitter_stability=round(js, 4),
                score=axis3_score,
            )

            # Axis 4: TF-regulon directional consistency
            axis4 = evaluate_regulon_consistency(
                lfc_map=base_pred.lfc_vs_baseline,
                regulons=self.regulons,
            )

            # Composite score & explicit falsification warnings
            if axis2.applicable:
                composite = (
                    0.25 * axis1.score
                    + 0.25 * axis2.score
                    + 0.25 * axis3.score
                    + 0.25 * axis4.score
                )
            else:
                composite = (axis1.score + axis3.score + axis4.score) / 3.0
            composite = round(float(np.clip(composite, 0.0, 1.0)), 4)

            warnings: list[str] = []
            if axis1.vehicle_overlap_jaccard > 0.35:
                warnings.append(
                    f"High DMSO vehicle overlap ({axis1.vehicle_overlap_jaccard * 100:.1f}%): "
                    "prediction may reflect nonspecific housekeeping drift."
                )
            if axis1.baseline_residual_l2 < 0.5:
                warnings.append(
                    f"Weak residual perturbation magnitude (L2={axis1.baseline_residual_l2:.3f})."
                )
            if axis2.applicable and axis2.risk_level == "HIGH":
                warnings.append(
                    f"HIGH name-memorization shortcut risk: SMILES-only retention dropped to "
                    f"{(axis2.smiles_only_retention or 0.0) * 100:.1f}% vs. "
                    f"Name-only {(axis2.name_only_retention or 0.0) * 100:.1f}%."
                )
            elif axis2.applicable and axis2.risk_level == "MODERATE":
                warnings.append(
                    f"Moderate shortcut sensitivity: SMILES-only retention="
                    f"{(axis2.smiles_only_retention or 0.0) * 100:.1f}%."
                )
            if axis3.dropout_stability < 0.55:
                warnings.append(
                    f"Fragile under {int(dropout_rate * 100)}% single-cell gene dropout "
                    f"(stability={axis3.dropout_stability * 100:.1f}%)."
                )
            if axis3.rank_jitter_stability < 0.65:
                warnings.append(
                    f"Sensitive to near-tie expression rank swaps "
                    f"(jitter stability={axis3.rank_jitter_stability * 100:.1f}%)."
                )
            if axis4.edge_concordance is not None and axis4.edge_concordance < 0.65:
                warnings.append(
                    f"TF-regulon directional contradiction: only "
                    f"{axis4.n_concordant_edges}/{axis4.n_evaluated_edges} active edges concordant."
                )

            if composite >= 0.75 and not any("HIGH" in w or "contradiction" in w for w in warnings):
                verdict = "HIGH_CONFIDENCE"
            elif composite >= 0.50:
                verdict = "MODERATE_VERIFY"
            else:
                verdict = "LOW_CONFIDENCE_FLAGGED"

            run.log_result("composite_calibration_score", composite)
            run.log_result("verdict", verdict)
            run.log_result("shortcut_risk_level", axis2.risk_level)
            run.log_result("dropout_stability", axis3.dropout_stability)
            run.log_result("regulon_score", axis4.score)
            run_id = getattr(run, "run_id", None) or getattr(run, "id", None)

        report = CalibrationAuditReport(
            audit_id=audit_id,
            backend_model=self.backend.model_id,
            decoder_spec=self.decoder.spec,
            cell_id=cell.cell_id,
            cell_type=cell.cell_type,
            perturbation=perturbation,
            baseline_prediction_id=base_pred.prediction_id,
            temperature=temperature,
            seed=seed,
            mean_shift_gain=axis1,
            shortcut_ablation=axis2,
            dropout_sensitivity=axis3,
            regulon_consistency=axis4,
            composite_calibration_score=composite,
            verdict=verdict,  # type: ignore[arg-type]
            warnings=warnings,
            daftar_run_id=str(run_id) if run_id else None,
        )
        if save:
            report.save(self.workspace_dir)
        return report