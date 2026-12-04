from __future__ import annotations

import hashlib
from pathlib import Path

import daftar
import numpy as np

from derman.anndata_io import build_demo_compound_library
from derman.backend import CellGemmaBackend
from derman.decoder import ExpressionDecoder
from derman.engine import PerturbationEngine
from derman.preprocessing import normalize_gene_symbol
from derman.schema import (
    CellProfile,
    CompoundCandidate,
    CompoundWindowResult,
    GeneEnsembleStats,
    PerturbationPrediction,
    TherapeuticObjective,
    TherapeuticWindowReport,
)


def compute_rank_stability(
    predictions: list[PerturbationPrediction],
    top_k: int = 20,
) -> float:
    """Mean pairwise signed top-K Jaccard stability across Monte Carlo replicates."""
    if len(predictions) <= 1:
        return 1.0

    sets: list[set[str]] = [
        {s.raw_token for s in pred.residual_shifts[:top_k]} for pred in predictions
    ]
    overlaps: list[float] = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            union = sets[i] | sets[j]
            if not union:
                overlaps.append(1.0)
            else:
                overlaps.append(len(sets[i] & sets[j]) / len(union))
    return float(np.mean(overlaps)) if overlaps else 1.0


def score_target_efficacy(
    lfc_map: dict[str, float],
    objective: TherapeuticObjective,
) -> float:
    """Directional on-target score: positive when up-goals rise and down-goals fall."""
    components: list[float] = []
    for gene in objective.target_up_genes:
        g = normalize_gene_symbol(gene)
        components.append(float(lfc_map.get(g, 0.0)))
    for gene in objective.target_down_genes:
        g = normalize_gene_symbol(gene)
        components.append(-float(lfc_map.get(g, 0.0)))
    return float(np.mean(components)) if components else 0.0


def score_bystander_toxicity(
    lfc_map: dict[str, float],
    objective: TherapeuticObjective,
) -> float:
    """Non-negative collateral penalty when guarded healthy-tissue genes shift adversely."""
    penalties: list[float] = []
    for gene in objective.bystander_avoid_up_genes:
        g = normalize_gene_symbol(gene)
        penalties.append(max(0.0, float(lfc_map.get(g, 0.0))))
    for gene in objective.bystander_avoid_down_genes:
        g = normalize_gene_symbol(gene)
        penalties.append(max(0.0, -float(lfc_map.get(g, 0.0))))
    return float(np.mean(penalties)) if penalties else 0.0


def aggregate_gene_ensemble(
    predictions: list[PerturbationPrediction],
    tracked_genes: list[str],
) -> list[GeneEnsembleStats]:
    """Summarize Monte Carlo mean/std LFC and directional agreement for tracked genes."""
    seen: list[str] = []
    for g in tracked_genes:
        ng = normalize_gene_symbol(g)
        if ng not in seen:
            seen.append(ng)

    out: list[GeneEnsembleStats] = []
    for gene in seen:
        lfcs = [float(p.lfc_vs_baseline.get(gene, 0.0)) for p in predictions]
        exprs = [float(p.predicted_expression.get(gene, 0.0)) for p in predictions]
        mean_lfc = float(np.mean(lfcs)) if lfcs else 0.0
        std_lfc = float(np.std(lfcs)) if len(lfcs) > 1 else 0.0

        if abs(mean_lfc) < 1e-6:
            sign_cons = float(np.mean([abs(v) < 1e-6 for v in lfcs])) if lfcs else 1.0
        elif mean_lfc > 0:
            sign_cons = float(np.mean([v > 0 for v in lfcs]))
        else:
            sign_cons = float(np.mean([v < 0 for v in lfcs]))

        out.append(
            GeneEnsembleStats(
                gene=gene,
                mean_lfc=round(mean_lfc, 4),
                std_lfc=round(std_lfc, 4),
                sign_consistency=round(sign_cons, 4),
                mean_predicted_expr=round(float(np.mean(exprs)) if exprs else 0.0, 4),
            )
        )
    return out


def identify_pareto_frontier(results: list[CompoundWindowResult]) -> set[str]:
    """Return candidate_ids not dominated on (maximize target_efficacy, minimize bystander_toxicity)."""
    pareto: set[str] = set()
    for cand in results:
        dominated = False
        for other in results:
            if other.candidate_id == cand.candidate_id:
                continue
            ge_eff = other.target_efficacy >= cand.target_efficacy - 1e-9
            le_tox = other.bystander_toxicity <= cand.bystander_toxicity + 1e-9
            strictly_better = (
                other.target_efficacy > cand.target_efficacy + 1e-9
                or other.bystander_toxicity < cand.bystander_toxicity - 1e-9
            )
            if ge_eff and le_tox and strictly_better:
                dominated = True
                break
        if not dominated:
            pareto.add(cand.candidate_id)
    return pareto


class TherapeuticWindowScreener:
    """Runs paired Target vs. Healthy-Bystander virtual screens with Monte Carlo stability."""

    def __init__(
        self,
        workspace_dir: Path,
        backend: CellGemmaBackend,
        decoder: ExpressionDecoder,
    ) -> None:
        self.workspace_dir = workspace_dir
        self.backend = backend
        self.decoder = decoder
        self._engine = PerturbationEngine(
            workspace_dir=workspace_dir,
            backend=backend,
            decoder=decoder,
        )

    def screen(
        self,
        target_cell: CellProfile,
        bystander_cell: CellProfile,
        candidates: list[CompoundCandidate] | None = None,
        objective: TherapeuticObjective | None = None,
        n_replicates: int = 3,
        temperature: float = 0.7,
        max_new_tokens: int = 384,
        base_seed: int = 0,
        save_individual_predictions: bool = False,
        save: bool = True,
    ) -> TherapeuticWindowReport:
        active_candidates = candidates if candidates is not None else build_demo_compound_library()
        if not active_candidates:
            raise ValueError("At least one CompoundCandidate is required for screening.")
        if n_replicates < 1:
            raise ValueError("n_replicates must be >= 1.")

        obj = objective if objective is not None else TherapeuticObjective()
        digest = hashlib.sha256(
            f"{self.backend.model_id}|{self.decoder.spec.decoder_id}|"
            f"{target_cell.cell_id}|{bystander_cell.cell_id}|{obj.name}|"
            f"{','.join(c.candidate_id for c in active_candidates)}|"
            f"{n_replicates}|{temperature}|{base_seed}".encode()
        ).hexdigest()[:10]
        screen_id = f"screen-{digest}"

        params = {
            "screen_id": screen_id,
            "backend_model": self.backend.model_id,
            "decoder_id": self.decoder.spec.decoder_id,
            "target_cell_id": target_cell.cell_id,
            "bystander_cell_id": bystander_cell.cell_id,
            "objective": obj.name,
            "n_candidates": len(active_candidates),
            "n_replicates": n_replicates,
            "temperature": temperature,
            "base_seed": base_seed,
        }

        target_tracked = [*obj.target_up_genes, *obj.target_down_genes]
        bystander_tracked = [*obj.bystander_avoid_up_genes, *obj.bystander_avoid_down_genes]

        with daftar.track("derman.screen.therapeutic_window", params=params, seed=base_seed) as run:
            raw_results: list[CompoundWindowResult] = []
            for cand in active_candidates:
                t_preds: list[PerturbationPrediction] = []
                b_preds: list[PerturbationPrediction] = []
                t_effs: list[float] = []
                b_toxs: list[float] = []

                for rep_idx in range(n_replicates):
                    rep_seed = base_seed + rep_idx
                    tp = self._engine.predict(
                        cell=target_cell,
                        perturbation=cand.perturbation,
                        temperature=temperature,
                        max_new_tokens=max_new_tokens,
                        seed=rep_seed,
                        save=save_individual_predictions,
                    )
                    bp = self._engine.predict(
                        cell=bystander_cell,
                        perturbation=cand.perturbation,
                        temperature=temperature,
                        max_new_tokens=max_new_tokens,
                        seed=rep_seed,
                        save=save_individual_predictions,
                    )
                    t_preds.append(tp)
                    b_preds.append(bp)
                    t_effs.append(score_target_efficacy(tp.lfc_vs_baseline, obj))
                    b_toxs.append(score_bystander_toxicity(bp.lfc_vs_baseline, obj))

                mean_eff = float(np.mean(t_effs))
                std_eff = float(np.std(t_effs)) if len(t_effs) > 1 else 0.0
                mean_tox = float(np.mean(b_toxs))
                std_tox = float(np.std(b_toxs)) if len(b_toxs) > 1 else 0.0
                twi = mean_eff - obj.bystander_penalty_weight * mean_tox

                raw_results.append(
                    CompoundWindowResult(
                        candidate_id=cand.candidate_id,
                        perturbation_label=cand.perturbation.label,
                        mechanism_class=cand.mechanism_class,
                        n_replicates=n_replicates,
                        target_efficacy=round(mean_eff, 4),
                        target_efficacy_std=round(std_eff, 4),
                        bystander_toxicity=round(mean_tox, 4),
                        bystander_toxicity_std=round(std_tox, 4),
                        therapeutic_window_index=round(twi, 4),
                        target_rank_stability=round(compute_rank_stability(t_preds), 4),
                        bystander_rank_stability=round(compute_rank_stability(b_preds), 4),
                        target_gene_stats=aggregate_gene_ensemble(t_preds, target_tracked),
                        bystander_gene_stats=aggregate_gene_ensemble(b_preds, bystander_tracked),
                        target_prediction_ids=[p.prediction_id for p in t_preds],
                        bystander_prediction_ids=[p.prediction_id for p in b_preds],
                    )
                )

            pareto_ids = identify_pareto_frontier(raw_results)
            ranked = sorted(
                [
                    r.model_copy(update={"is_pareto_optimal": r.candidate_id in pareto_ids})
                    for r in raw_results
                ],
                key=lambda r: (-r.therapeutic_window_index, r.bystander_toxicity, r.candidate_id),
            )
            pareto_ordered = [r.candidate_id for r in ranked if r.is_pareto_optimal]

            run.log_result("top_candidate", ranked[0].candidate_id)
            run.log_result("top_twi", ranked[0].therapeutic_window_index)
            run.log_result("n_pareto_optimal", len(pareto_ordered))
            run_id = getattr(run, "run_id", None) or getattr(run, "id", None)

        report = TherapeuticWindowReport(
            screen_id=screen_id,
            backend_model=self.backend.model_id,
            decoder_spec=self.decoder.spec,
            target_cell_id=target_cell.cell_id,
            target_cell_type=target_cell.cell_type,
            bystander_cell_id=bystander_cell.cell_id,
            bystander_cell_type=bystander_cell.cell_type,
            objective=obj,
            temperature=temperature,
            n_replicates=n_replicates,
            n_candidates=len(ranked),
            pareto_candidate_ids=pareto_ordered,
            results=ranked,
            daftar_run_id=str(run_id) if run_id else None,
        )
        if save:
            report.save(self.workspace_dir)
        return report