from __future__ import annotations

import hashlib
import math
from pathlib import Path

import daftar

from derman.anndata_io import build_demo_compound_library
from derman.backend import CellGemmaBackend
from derman.decoder import ExpressionDecoder
from derman.engine import PerturbationEngine
from derman.preprocessing import normalize_gene_symbol, rank_expressed_genes
from derman.schema import (
    CellProfile,
    ClosedLoopDriftMetrics,
    CompoundCandidate,
    EscapePathwayHit,
    PerturbationPrediction,
    SequentialPlanReport,
    SequentialRegimenResult,
    TherapeuticObjective,
)
from derman.screener import score_bystander_toxicity, score_target_efficacy

DEFAULT_ESCAPE_MARKERS: tuple[tuple[str, str], ...] = (
    ("CD274", "immune_checkpoint_escape"),
    ("ABCB1", "drug_efflux_escape"),
    ("BCL2", "anti_apoptotic_survival"),
    ("DDIT3", "er_stress_upr"),
    ("ATF4", "er_stress_upr"),
    ("VIM", "emt_plasticity"),
    ("VEGFA", "angiogenic_escape"),
)


def compute_lfc_map(
    baseline_expr: dict[str, float],
    final_expr: dict[str, float],
) -> dict[str, float]:
    """Compute natural-log1p -> linear log2 fold-change matching ExpressionDecoder.decode()."""
    genes = sorted(set(baseline_expr.keys()) | set(final_expr.keys()))
    out: dict[str, float] = {}
    for g in genes:
        base_v = float(baseline_expr.get(g, 0.0))
        final_v = float(final_expr.get(g, 0.0))
        lin_base = math.expm1(max(0.0, base_v)) + 0.1
        lin_final = math.expm1(max(0.0, final_v)) + 0.1
        out[g] = round(math.log2(lin_final / lin_base), 4)
    return out


def build_adapted_cell_profile(
    base_cell: CellProfile,
    step1_prediction: PerturbationPrediction,
    step_tag: str,
) -> CellProfile:
    """Close the dynamical loop: convert decoded Stage 2 expression into a new Stage 1 CellProfile."""
    adapted_expr = {
        normalize_gene_symbol(g): max(0.0, round(float(v), 6))
        for g, v in step1_prediction.predicted_expression.items()
    }
    return base_cell.model_copy(
        update={
            "cell_id": f"{base_cell.cell_id}__after_{step_tag}",
            "expression": adapted_expr,
            "top_genes": rank_expressed_genes(adapted_expr),
        }
    )


def _l2_distance(expr_a: dict[str, float], expr_b: dict[str, float]) -> float:
    genes = set(expr_a.keys()) | set(expr_b.keys())
    return math.sqrt(sum((float(expr_b.get(g, 0.0)) - float(expr_a.get(g, 0.0))) ** 2 for g in genes))


def compute_closed_loop_drift(
    s0_expr: dict[str, float],
    s1_expr: dict[str, float],
    s2_expr: dict[str, float],
) -> ClosedLoopDriftMetrics:
    """Measure autoregressive step shifts and newly induced zero-baseline genes."""
    step1_l2 = _l2_distance(s0_expr, s1_expr)
    step2_l2 = _l2_distance(s1_expr, s2_expr)
    cum_l2 = _l2_distance(s0_expr, s2_expr)
    base_norm = max(1e-6, math.sqrt(sum(float(v) ** 2 for v in s0_expr.values())))
    rel_shift = cum_l2 / base_norm
    newly_induced = sum(
        1 for g, v in s1_expr.items() if float(v) > 0.0 and float(s0_expr.get(g, 0.0)) <= 0.0
    )

    if rel_shift > 0.65 or newly_induced > 30:
        risk = "HIGH"
    elif rel_shift > 0.35 or newly_induced > 10:
        risk = "MODERATE"
    else:
        risk = "LOW"

    return ClosedLoopDriftMetrics(
        step1_l2_shift=round(step1_l2, 4),
        step2_l2_shift=round(step2_l2, 4),
        cumulative_l2_shift=round(cum_l2, 4),
        newly_induced_genes_step1=newly_induced,
        relative_cumulative_shift=round(rel_shift, 4),
        extrapolation_risk=risk,  # type: ignore[arg-type]
    )


def detect_escape_pathways(
    lfc_step1: dict[str, float],
    lfc_cumulative: dict[str, float],
    escape_markers: tuple[tuple[str, str], ...] = DEFAULT_ESCAPE_MARKERS,
    threshold: float = 0.75,
) -> list[EscapePathwayHit]:
    """Identify compensatory survival pathways triggered in Step 1 or emerging in Step 2."""
    hits: list[EscapePathwayHit] = []
    for raw_gene, pathway in escape_markers:
        gene = normalize_gene_symbol(raw_gene)
        v1 = float(lfc_step1.get(gene, 0.0))
        v2 = float(lfc_cumulative.get(gene, 0.0))

        if v1 >= threshold:
            status = "TRIGGERED_STEP1_CLOSED" if v2 < threshold * 0.5 else "TRIGGERED_STEP1_PERSISTS"
            hits.append(
                EscapePathwayHit(
                    pathway=pathway,
                    gene=gene,
                    lfc_after_step1=round(v1, 4),
                    lfc_after_step2=round(v2, 4),
                    status=status,  # type: ignore[arg-type]
                )
            )
        elif v2 >= threshold:
            hits.append(
                EscapePathwayHit(
                    pathway=pathway,
                    gene=gene,
                    lfc_after_step1=round(v1, 4),
                    lfc_after_step2=round(v2, 4),
                    status="EMERGED_STEP2",
                )
            )
    return hits


def identify_sequential_pareto(results: list[SequentialRegimenResult]) -> set[str]:
    """Return regimen_ids not dominated on (maximize cumulative_target_efficacy, minimize cumulative_bystander_toxicity)."""
    pareto: set[str] = set()
    for cand in results:
        dominated = False
        for other in results:
            if other.regimen_id == cand.regimen_id:
                continue
            ge_eff = other.cumulative_target_efficacy >= cand.cumulative_target_efficacy - 1e-9
            le_tox = other.cumulative_bystander_toxicity <= cand.cumulative_bystander_toxicity + 1e-9
            strictly_better = (
                other.cumulative_target_efficacy > cand.cumulative_target_efficacy + 1e-9
                or other.cumulative_bystander_toxicity < cand.cumulative_bystander_toxicity - 1e-9
            )
            if ge_eff and le_tox and strictly_better:
                dominated = True
                break
        if not dominated:
            pareto.add(cand.regimen_id)
    return pareto


class ClosedLoopSequencer:
    """Closed-loop 2-step sensitization simulator & beam planner over CellGemma."""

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

    def _evaluate_sequence_pair(
        self,
        primer: CompoundCandidate,
        followup: CompoundCandidate,
        target_cell: CellProfile,
        bystander_cell: CellProfile,
        step1_target_pred: PerturbationPrediction,
        step1_bystander_pred: PerturbationPrediction,
        followup_alone_eff: float,
        objective: TherapeuticObjective,
        temperature: float,
        max_new_tokens: int,
        seed: int,
        save_predictions: bool,
    ) -> SequentialRegimenResult:
        s1_target = build_adapted_cell_profile(target_cell, step1_target_pred, primer.candidate_id)
        b1_bystander = build_adapted_cell_profile(
            bystander_cell, step1_bystander_pred, primer.candidate_id
        )

        step2_target_pred = self._engine.predict(
            cell=s1_target,
            perturbation=followup.perturbation,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            seed=seed,
            save=save_predictions,
        )
        step2_bystander_pred = self._engine.predict(
            cell=b1_bystander,
            perturbation=followup.perturbation,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            seed=seed,
            save=save_predictions,
        )

        cum_target_lfc = compute_lfc_map(
            target_cell.expression, step2_target_pred.predicted_expression
        )
        cum_bystander_lfc = compute_lfc_map(
            bystander_cell.expression, step2_bystander_pred.predicted_expression
        )

        step1_eff = score_target_efficacy(step1_target_pred.lfc_vs_baseline, objective)
        cum_eff = score_target_efficacy(cum_target_lfc, objective)
        synergy_gain = cum_eff - max(step1_eff, followup_alone_eff)

        step1_tox = score_bystander_toxicity(step1_bystander_pred.lfc_vs_baseline, objective)
        cum_tox = score_bystander_toxicity(cum_bystander_lfc, objective)
        cum_twi = cum_eff - objective.bystander_penalty_weight * cum_tox

        escape_hits = detect_escape_pathways(
            lfc_step1=step1_target_pred.lfc_vs_baseline,
            lfc_cumulative=cum_target_lfc,
        )
        n_unresolved = sum(1 for h in escape_hits if h.status != "TRIGGERED_STEP1_CLOSED")

        drift = compute_closed_loop_drift(
            s0_expr=target_cell.expression,
            s1_expr=step1_target_pred.predicted_expression,
            s2_expr=step2_target_pred.predicted_expression,
        )

        tracked_genes = [
            *objective.target_up_genes,
            *objective.target_down_genes,
            *(g for g, _p in DEFAULT_ESCAPE_MARKERS),
        ]
        trajectory: dict[str, list[float]] = {}
        for raw_g in tracked_genes:
            g = normalize_gene_symbol(raw_g)
            if g not in trajectory:
                trajectory[g] = [
                    round(float(target_cell.expression.get(g, 0.0)), 4),
                    round(float(step1_target_pred.predicted_expression.get(g, 0.0)), 4),
                    round(float(step2_target_pred.predicted_expression.get(g, 0.0)), 4),
                ]

        return SequentialRegimenResult(
            regimen_id=f"{primer.candidate_id}__to__{followup.candidate_id}",
            primer_id=primer.candidate_id,
            primer_label=primer.perturbation.label,
            followup_id=followup.candidate_id,
            followup_label=followup.perturbation.label,
            step1_target_efficacy=round(step1_eff, 4),
            followup_alone_target_efficacy=round(followup_alone_eff, 4),
            cumulative_target_efficacy=round(cum_eff, 4),
            priming_synergy_gain=round(synergy_gain, 4),
            step1_bystander_toxicity=round(step1_tox, 4),
            cumulative_bystander_toxicity=round(cum_tox, 4),
            cumulative_twi=round(cum_twi, 4),
            escape_hits=escape_hits,
            n_unresolved_escapes=n_unresolved,
            drift=drift,
            target_trajectory_genes=trajectory,
            step1_prediction_id=step1_target_pred.prediction_id,
            step2_prediction_id=step2_target_pred.prediction_id,
        )

    def _finalize_results(
        self,
        raw_results: list[SequentialRegimenResult],
    ) -> tuple[list[SequentialRegimenResult], list[str]]:
        twi_lookup = {(r.primer_id, r.followup_id): r.cumulative_twi for r in raw_results}
        pareto_ids = identify_sequential_pareto(raw_results)

        enriched: list[SequentialRegimenResult] = []
        for r in raw_results:
            rev_twi = twi_lookup.get((r.followup_id, r.primer_id))
            asym = (
                round(r.cumulative_twi - rev_twi, 4)
                if (rev_twi is not None and r.primer_id != r.followup_id)
                else None
            )
            enriched.append(
                r.model_copy(
                    update={
                        "order_asymmetry_twi": asym,
                        "is_pareto_optimal": r.regimen_id in pareto_ids,
                    }
                )
            )

        ranked = sorted(
            enriched,
            key=lambda r: (
                -r.cumulative_twi,
                r.n_unresolved_escapes,
                r.cumulative_bystander_toxicity,
                r.regimen_id,
            ),
        )
        pareto_ordered = [r.regimen_id for r in ranked if r.is_pareto_optimal]
        return ranked, pareto_ordered

    def simulate_pair(
        self,
        primer: CompoundCandidate,
        followup: CompoundCandidate,
        target_cell: CellProfile,
        bystander_cell: CellProfile,
        objective: TherapeuticObjective | None = None,
        compare_reverse: bool = True,
        temperature: float = 0.7,
        max_new_tokens: int = 384,
        seed: int = 0,
        save_predictions: bool = False,
        save: bool = True,
    ) -> SequentialPlanReport:
        """Simulate one closed-loop A -> B pair (and optionally reverse B -> A for order asymmetry)."""
        obj = objective if objective is not None else TherapeuticObjective()
        digest = hashlib.sha256(
            f"pair|{self.backend.model_id}|{self.decoder.spec.decoder_id}|"
            f"{target_cell.cell_id}|{bystander_cell.cell_id}|"
            f"{primer.candidate_id}|{followup.candidate_id}|{compare_reverse}|"
            f"{temperature}|{seed}".encode()
        ).hexdigest()[:10]
        plan_id = f"seq-{digest}"

        params = {
            "plan_id": plan_id,
            "mode": "pair",
            "backend_model": self.backend.model_id,
            "decoder_id": self.decoder.spec.decoder_id,
            "target_cell_id": target_cell.cell_id,
            "bystander_cell_id": bystander_cell.cell_id,
            "primer_id": primer.candidate_id,
            "followup_id": followup.candidate_id,
            "compare_reverse": compare_reverse,
            "temperature": temperature,
            "seed": seed,
        }

        with daftar.track("derman.sequence.simulate_pair", params=params, seed=seed) as run:
            p_t1 = self._engine.predict(
                cell=target_cell,
                perturbation=primer.perturbation,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                seed=seed,
                save=save_predictions,
            )
            p_b1 = self._engine.predict(
                cell=bystander_cell,
                perturbation=primer.perturbation,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                seed=seed,
                save=save_predictions,
            )

            if followup.candidate_id == primer.candidate_id:
                f_t1, f_b1 = p_t1, p_b1
            else:
                f_t1 = self._engine.predict(
                    cell=target_cell,
                    perturbation=followup.perturbation,
                    temperature=temperature,
                    max_new_tokens=max_new_tokens,
                    seed=seed,
                    save=save_predictions,
                )
                f_b1 = self._engine.predict(
                    cell=bystander_cell,
                    perturbation=followup.perturbation,
                    temperature=temperature,
                    max_new_tokens=max_new_tokens,
                    seed=seed,
                    save=save_predictions,
                )

            p_eff = score_target_efficacy(p_t1.lfc_vs_baseline, obj)
            f_eff = score_target_efficacy(f_t1.lfc_vs_baseline, obj)

            raw_results = [
                self._evaluate_sequence_pair(
                    primer=primer,
                    followup=followup,
                    target_cell=target_cell,
                    bystander_cell=bystander_cell,
                    step1_target_pred=p_t1,
                    step1_bystander_pred=p_b1,
                    followup_alone_eff=f_eff,
                    objective=obj,
                    temperature=temperature,
                    max_new_tokens=max_new_tokens,
                    seed=seed,
                    save_predictions=save_predictions,
                )
            ]

            selected_primers = [primer.candidate_id]
            if compare_reverse and primer.candidate_id != followup.candidate_id:
                selected_primers.append(followup.candidate_id)
                raw_results.append(
                    self._evaluate_sequence_pair(
                        primer=followup,
                        followup=primer,
                        target_cell=target_cell,
                        bystander_cell=bystander_cell,
                        step1_target_pred=f_t1,
                        step1_bystander_pred=f_b1,
                        followup_alone_eff=p_eff,
                        objective=obj,
                        temperature=temperature,
                        max_new_tokens=max_new_tokens,
                        seed=seed,
                        save_predictions=save_predictions,
                    )
                )

            ranked, pareto_ordered = self._finalize_results(raw_results)
            run.log_result("top_regimen", ranked[0].regimen_id)
            run.log_result("top_cumulative_twi", ranked[0].cumulative_twi)
            run.log_result("top_priming_synergy", ranked[0].priming_synergy_gain)
            run_id = getattr(run, "run_id", None) or getattr(run, "id", None)

        report = SequentialPlanReport(
            plan_id=plan_id,
            backend_model=self.backend.model_id,
            decoder_spec=self.decoder.spec,
            target_cell_id=target_cell.cell_id,
            target_cell_type=target_cell.cell_type,
            bystander_cell_id=bystander_cell.cell_id,
            bystander_cell_type=bystander_cell.cell_type,
            objective=obj,
            beam_width=len(selected_primers),
            temperature=temperature,
            seed=seed,
            n_step1_candidates=len(selected_primers),
            selected_primer_ids=selected_primers,
            n_regimens_evaluated=len(ranked),
            pareto_regimen_ids=pareto_ordered,
            results=ranked,
            daftar_run_id=str(run_id) if run_id else None,
        )
        if save:
            report.save(self.workspace_dir)
        return report

    def plan(
        self,
        target_cell: CellProfile,
        bystander_cell: CellProfile,
        candidates: list[CompoundCandidate] | None = None,
        objective: TherapeuticObjective | None = None,
        beam_width: int = 3,
        allow_repeat: bool = True,
        temperature: float = 0.7,
        max_new_tokens: int = 384,
        seed: int = 0,
        save_predictions: bool = False,
        save: bool = True,
    ) -> SequentialPlanReport:
        """2-step beam planner: screen Step-1 primers, feed top beam_width states into Step-2 follow-ups."""
        active_candidates = candidates if candidates is not None else build_demo_compound_library()
        if not active_candidates:
            raise ValueError("At least one CompoundCandidate is required for sequential planning.")
        if beam_width < 1:
            raise ValueError("beam_width must be >= 1.")

        obj = objective if objective is not None else TherapeuticObjective()
        eff_beam = min(beam_width, len(active_candidates))

        digest = hashlib.sha256(
            f"plan|{self.backend.model_id}|{self.decoder.spec.decoder_id}|"
            f"{target_cell.cell_id}|{bystander_cell.cell_id}|{obj.name}|"
            f"{','.join(c.candidate_id for c in active_candidates)}|"
            f"{eff_beam}|{allow_repeat}|{temperature}|{seed}".encode()
        ).hexdigest()[:10]
        plan_id = f"seqplan-{digest}"

        params = {
            "plan_id": plan_id,
            "mode": "beam_plan",
            "backend_model": self.backend.model_id,
            "decoder_id": self.decoder.spec.decoder_id,
            "target_cell_id": target_cell.cell_id,
            "bystander_cell_id": bystander_cell.cell_id,
            "objective": obj.name,
            "n_candidates": len(active_candidates),
            "beam_width": eff_beam,
            "allow_repeat": allow_repeat,
            "temperature": temperature,
            "seed": seed,
        }

        with daftar.track("derman.sequence.plan_beam", params=params, seed=seed) as run:
            # Step 1 rollout across all candidates on Target & Healthy Bystander
            step1_cache: dict[str, tuple[PerturbationPrediction, PerturbationPrediction, float, float]] = {}
            for cand in active_candidates:
                t1 = self._engine.predict(
                    cell=target_cell,
                    perturbation=cand.perturbation,
                    temperature=temperature,
                    max_new_tokens=max_new_tokens,
                    seed=seed,
                    save=save_predictions,
                )
                b1 = self._engine.predict(
                    cell=bystander_cell,
                    perturbation=cand.perturbation,
                    temperature=temperature,
                    max_new_tokens=max_new_tokens,
                    seed=seed,
                    save=save_predictions,
                )
                eff1 = score_target_efficacy(t1.lfc_vs_baseline, obj)
                tox1 = score_bystander_toxicity(b1.lfc_vs_baseline, obj)
                twi1 = eff1 - obj.bystander_penalty_weight * tox1
                step1_cache[cand.candidate_id] = (t1, b1, eff1, twi1)

            # Select top beam_width Step-1 primers by Step-1 Therapeutic Window Index
            primers = sorted(
                active_candidates,
                key=lambda c: (-step1_cache[c.candidate_id][3], c.candidate_id),
            )[:eff_beam]
            selected_primer_ids = [p.candidate_id for p in primers]

            # Step 2 closed-loop rollout from each selected primer's adapted (s1, b1) state
            raw_results: list[SequentialRegimenResult] = []
            for primer in primers:
                p_t1, p_b1, _p_eff, _p_twi = step1_cache[primer.candidate_id]
                for followup in active_candidates:
                    if not allow_repeat and followup.candidate_id == primer.candidate_id:
                        continue
                    f_eff = step1_cache[followup.candidate_id][2]
                    raw_results.append(
                        self._evaluate_sequence_pair(
                            primer=primer,
                            followup=followup,
                            target_cell=target_cell,
                            bystander_cell=bystander_cell,
                            step1_target_pred=p_t1,
                            step1_bystander_pred=p_b1,
                            followup_alone_eff=f_eff,
                            objective=obj,
                            temperature=temperature,
                            max_new_tokens=max_new_tokens,
                            seed=seed,
                            save_predictions=save_predictions,
                        )
                    )

            ranked, pareto_ordered = self._finalize_results(raw_results)
            run.log_result("top_regimen", ranked[0].regimen_id)
            run.log_result("top_cumulative_twi", ranked[0].cumulative_twi)
            run.log_result("top_priming_synergy", ranked[0].priming_synergy_gain)
            run.log_result("n_pareto_regimens", len(pareto_ordered))
            run_id = getattr(run, "run_id", None) or getattr(run, "id", None)

        report = SequentialPlanReport(
            plan_id=plan_id,
            backend_model=self.backend.model_id,
            decoder_spec=self.decoder.spec,
            target_cell_id=target_cell.cell_id,
            target_cell_type=target_cell.cell_type,
            bystander_cell_id=bystander_cell.cell_id,
            bystander_cell_type=bystander_cell.cell_type,
            objective=obj,
            beam_width=eff_beam,
            temperature=temperature,
            seed=seed,
            n_step1_candidates=len(active_candidates),
            selected_primer_ids=selected_primer_ids,
            n_regimens_evaluated=len(ranked),
            pareto_regimen_ids=pareto_ordered,
            results=ranked,
            daftar_run_id=str(run_id) if run_id else None,
        )
        if save:
            report.save(self.workspace_dir)
        return report