from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from derman.anndata_io import build_demo_compound_library
from derman.auditor import CalibrationAuditor
from derman.backend import CellGemmaBackend
from derman.decoder import ExpressionDecoder
from derman.engine import PerturbationEngine
from derman.preprocessing import build_demo_profiles
from derman.schema import (
    CompoundCandidate,
    LabQueryResponse,
    LabRouteDecision,
    PerturbationItem,
    PerturbationKind,
    PerturbationSpec,
    TherapeuticObjective,
)
from derman.screener import TherapeuticWindowScreener
from derman.sequencer import ClosedLoopSequencer

ALLOWED_INTENTS = frozenset(
    {
        "predict_perturbation",
        "screen_therapeutic_window",
        "audit_calibration",
        "simulate_sequence",
        "plan_sequential_regimens",
    }
)

TOOL_DECLARATIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "predict_perturbation",
            "description": "Predict Stage 1 + Stage 2 transcriptional response of a single drug or cytokine on one cell preset.",
            "parameters": {
                "type": "object",
                "properties": {
                    "drug": {"type": "string", "description": "Compound or cytokine name (e.g. Trametinib, Panobinostat, IFNG)."},
                    "preset": {
                        "type": "string",
                        "enum": ["thyroid_tumor_low_gpnmb", "healthy_bystander_epithelium"],
                    },
                },
                "required": ["drug"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "screen_therapeutic_window",
            "description": "Screen the compound library across paired target tumor vs. healthy bystander cells to rank Therapeutic Window Index (TWI) and Pareto frontier.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target_up": {"type": "array", "items": {"type": "string"}},
                    "target_down": {"type": "array", "items": {"type": "string"}},
                    "replicates": {"type": "integer", "minimum": 1, "maximum": 10},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "audit_calibration",
            "description": "Run the 4-axis falsification and calibration audit (DMSO contrast, SMILES vs. name shortcut, dropout sensitivity, TF-regulon consistency) on a drug.",
            "parameters": {
                "type": "object",
                "properties": {
                    "drug": {"type": "string"},
                    "preset": {
                        "type": "string",
                        "enum": ["thyroid_tumor_low_gpnmb", "healthy_bystander_epithelium"],
                    },
                    "dropout_rate": {"type": "number", "minimum": 0.05, "maximum": 0.5},
                },
                "required": ["drug"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "simulate_sequence",
            "description": "Simulate a closed-loop 2-step sensitization sequence (primer drug A -> follow-up drug B) and compare reverse order (B -> A).",
            "parameters": {
                "type": "object",
                "properties": {
                    "primer": {"type": "string"},
                    "followup": {"type": "string"},
                    "compare_reverse": {"type": "boolean"},
                },
                "required": ["primer", "followup"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plan_sequential_regimens",
            "description": "Run closed-loop 2-step beam search across the compound library to discover sequential sensitization regimens and escape pathways.",
            "parameters": {
                "type": "object",
                "properties": {
                    "beam_width": {"type": "integer", "minimum": 1, "maximum": 6},
                    "allow_repeat": {"type": "boolean"},
                },
            },
        },
    },
]

_SYSTEM_ROUTER_PROMPT = (
    "You are the derman virtual-cell lab router. Convert the researcher's request into exactly one "
    "function call from the provided tools. Never invent biological predictions yourself."
)


def _find_mentioned_candidates(
    query: str,
    library: list[CompoundCandidate],
) -> list[CompoundCandidate]:
    q_low = query.lower()
    hits: list[tuple[int, CompoundCandidate]] = []
    for cand in library:
        names = [cand.candidate_id.lower(), *(it.name.lower() for it in cand.perturbation.items)]
        positions = [q_low.find(n) for n in names if q_low.find(n) != -1]
        if positions:
            hits.append((min(positions), cand))
    hits.sort(key=lambda pair: pair[0])
    return [cand for _pos, cand in hits]


def _resolve_candidate(name: str, library: list[CompoundCandidate]) -> CompoundCandidate:
    needle = name.strip().lower()
    for cand in library:
        if cand.candidate_id.lower() == needle or any(
            it.name.lower() == needle for it in cand.perturbation.items
        ):
            return cand
    return CompoundCandidate(
        candidate_id=needle.replace(" ", "_"),
        mechanism_class="custom",
        perturbation=PerturbationSpec(
            items=[PerturbationItem(kind=PerturbationKind.SMALL_MOLECULE, name=name.strip())]
        ),
    )


def _extract_preset(query: str) -> str:
    q_low = query.lower()
    if any(tok in q_low for tok in ("bystander", "healthy", "normal", "epithel", "melanocyt")):
        return "healthy_bystander_epithelium"
    return "thyroid_tumor_low_gpnmb"


def _deterministic_route(
    query: str,
    library: list[CompoundCandidate],
    fallback_reason: str | None = None,
) -> LabRouteDecision:
    q_low = query.lower()
    mentioned = _find_mentioned_candidates(query, library)

    # 1. Explicit 2-step sequence pair (e.g. "Trametinib followed by IFNG" or "Trametinib -> IFNG")
    seq_keywords = ("sequence", "sequential", "followed by", "then", "->", "prime", "priming", "sensitiz", "order")
    if len(mentioned) >= 2 and any(k in q_low for k in seq_keywords):
        primer_name = mentioned[0].perturbation.items[0].name
        followup_name = mentioned[1].perturbation.items[0].name
        compare_rev = "no reverse" not in q_low
        return LabRouteDecision(
            query=query,
            intent="simulate_sequence",
            arguments={
                "primer": primer_name,
                "followup": followup_name,
                "compare_reverse": compare_rev,
            },
            router_backend="deterministic_offline",
            fallback_reason=fallback_reason,
            explanation=f"Simulating closed-loop sequence {primer_name} -> {followup_name} (reverse comparison={'on' if compare_rev else 'off'}).",
        )

    # 2. Multi-compound 2-step beam planner
    if any(k in q_low for k in ("beam", "2-step", "two-step", "regimen", "plan sequence", "sequential plan", "escape")):
        beam_match = re.search(r"beam(?:\s+width)?\s*[=:]?\s*(\d+)", q_low)
        beam_width = max(1, min(6, int(beam_match.group(1)))) if beam_match else 3
        allow_repeat = "no repeat" not in q_low
        return LabRouteDecision(
            query=query,
            intent="plan_sequential_regimens",
            arguments={"beam_width": beam_width, "allow_repeat": allow_repeat},
            router_backend="deterministic_offline",
            fallback_reason=fallback_reason,
            explanation=f"Running 2-step closed-loop beam planner (beam_width={beam_width}).",
        )

    # 3. 4-axis falsification & calibration audit
    if any(k in q_low for k in ("audit", "falsif", "calibrat", "shortcut", "smiles", "dropout", "regulon", "dmso")):
        drug_name = mentioned[0].perturbation.items[0].name if mentioned else "Trametinib"
        preset = _extract_preset(query)
        drop_match = re.search(r"(\d+(?:\.\d+)?)\s*%", q_low)
        dropout_rate = float(drop_match.group(1)) / 100.0 if drop_match else 0.15
        dropout_rate = max(0.05, min(0.5, dropout_rate))
        return LabRouteDecision(
            query=query,
            intent="audit_calibration",
            arguments={"drug": drug_name, "preset": preset, "dropout_rate": round(dropout_rate, 3)},
            router_backend="deterministic_offline",
            fallback_reason=fallback_reason,
            explanation=f"Auditing {drug_name} on {preset} across all 4 falsification axes (dropout={int(dropout_rate * 100)}%).",
        )

    # 4. Paired therapeutic-window screening
    # 4. Paired therapeutic-window screening
    is_paired_screen = any(
        k in q_low
        for k in ("screen", "pareto", "window", "twi", "selectiv", "library", "rank", "compare")
    ) or (
        "bystander" in q_low and any(k in q_low for k in ("target", "tumor", "vs", "versus"))
    )
    if is_paired_screen:
        rep_match = re.search(r"(\d+)\s*(?:rep|replicate|sample)", q_low)
        replicates = max(1, min(10, int(rep_match.group(1)))) if rep_match else 3
        return LabRouteDecision(
            query=query,
            intent="screen_therapeutic_window",
            arguments={"replicates": replicates},
            router_backend="deterministic_offline",
            fallback_reason=fallback_reason,
            explanation=f"Running paired Target vs. Healthy-Bystander therapeutic-window screen ({replicates} Monte Carlo replicates).",
        )

    # 5. Default: single perturbation prediction
    drug_name = mentioned[0].perturbation.items[0].name if mentioned else "Trametinib"
    preset = _extract_preset(query)
    return LabRouteDecision(
        query=query,
        intent="predict_perturbation",
        arguments={"drug": drug_name, "preset": preset},
        router_backend="deterministic_offline",
        fallback_reason=fallback_reason,
        explanation=f"Running Stage 1 + Stage 2 CellGemma prediction for {drug_name} on {preset}.",
    )


class LabRouter:
    """Natural-language lab router backed by optional local FunctionGemma/Ollama with offline fallback."""

    def __init__(
        self,
        use_ollama: bool = False,
        ollama_model: str = "functiongemma",
        ollama_host: str = "http://127.0.0.1:11434",
        timeout_s: float = 30.0,
    ) -> None:
        self.use_ollama = use_ollama
        self.ollama_model = ollama_model
        self.ollama_host = ollama_host.rstrip("/")
        self.timeout_s = timeout_s

    def route(
        self,
        query: str,
        library: list[CompoundCandidate] | None = None,
    ) -> LabRouteDecision:
        active_lib = library if library is not None else build_demo_compound_library()
        if not self.use_ollama:
            return _deterministic_route(query, active_lib)

        try:
            import httpx

            payload = {
                "model": self.ollama_model,
                "messages": [
                    {"role": "system", "content": _SYSTEM_ROUTER_PROMPT},
                    {"role": "user", "content": query},
                ],
                "tools": TOOL_DECLARATIONS,
                "stream": False,
                "options": {"temperature": 0.0},
            }
            resp = httpx.post(
                f"{self.ollama_host}/api/chat",
                json=payload,
                timeout=self.timeout_s,
            )
            resp.raise_for_status()
            data = resp.json()
            tool_calls = data.get("message", {}).get("tool_calls") or []
            if not tool_calls:
                return _deterministic_route(
                    query,
                    active_lib,
                    fallback_reason=f"Ollama model '{self.ollama_model}' returned no tool_calls.",
                )

            fn = tool_calls[0].get("function", {})
            fn_name = str(fn.get("name", ""))
            raw_args = fn.get("arguments", {})
            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            if fn_name not in ALLOWED_INTENTS:
                return _deterministic_route(
                    query,
                    active_lib,
                    fallback_reason=f"Unsupported tool name from router: {fn_name!r}.",
                )

            return LabRouteDecision(
                query=query,
                intent=fn_name,  # type: ignore[arg-type]
                arguments=args,
                router_backend=f"ollama/{self.ollama_model}",
                explanation=f"Routed via {self.ollama_model} -> {fn_name}({args}).",
            )
        except Exception as exc:
            return _deterministic_route(
                query,
                active_lib,
                fallback_reason=f"Ollama router unavailable ({exc.__class__.__name__}); used offline router.",
            )

    def route_and_execute(
        self,
        query: str,
        workspace_dir: Path,
        backend: CellGemmaBackend,
        decoder: ExpressionDecoder,
        temperature: float = 0.7,
        max_new_tokens: int = 384,
        seed: int = 0,
    ) -> LabQueryResponse:
        library = build_demo_compound_library()
        profiles = build_demo_profiles()
        decision = self.route(query=query, library=library)
        args = decision.arguments

        if decision.intent == "predict_perturbation":
            drug = str(args.get("drug", "Trametinib"))
            preset = str(args.get("preset", "thyroid_tumor_low_gpnmb"))
            cell = profiles.get(preset, profiles["thyroid_tumor_low_gpnmb"])
            cand = _resolve_candidate(drug, library)
            engine = PerturbationEngine(workspace_dir=workspace_dir, backend=backend, decoder=decoder)
            pred = engine.predict(
                cell=cell,
                perturbation=cand.perturbation,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                seed=seed,
            )
            top_up = pred.top_upregulated[0].gene if pred.top_upregulated else "none"
            top_dn = pred.top_downregulated[0].gene if pred.top_downregulated else "none"
            return LabQueryResponse(
                decision=decision,
                artifact_type="prediction",
                artifact_id=pred.prediction_id,
                daftar_run_id=pred.daftar_run_id,
                summary=f"{pred.perturbation.label} on {pred.cell_type}: {pred.n_residual_tokens} shifts (top up: {top_up}, top down: {top_dn}).",
                result=pred.model_dump(mode="json"),
            )

        if decision.intent == "screen_therapeutic_window":
            replicates = int(args.get("replicates", 3))
            obj_kwargs: dict[str, Any] = {}
            if args.get("target_up"):
                obj_kwargs["target_up_genes"] = [str(g).upper() for g in args["target_up"]]  # type: ignore[index]
            if args.get("target_down"):
                obj_kwargs["target_down_genes"] = [str(g).upper() for g in args["target_down"]]  # type: ignore[index]
            objective = TherapeuticObjective(**obj_kwargs)
            screener = TherapeuticWindowScreener(
                workspace_dir=workspace_dir, backend=backend, decoder=decoder
            )
            report = screener.screen(
                target_cell=profiles["thyroid_tumor_low_gpnmb"],
                bystander_cell=profiles["healthy_bystander_epithelium"],
                candidates=library,
                objective=objective,
                n_replicates=max(1, min(10, replicates)),
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                base_seed=seed,
            )
            top = report.results[0]
            return LabQueryResponse(
                decision=decision,
                artifact_type="screen",
                artifact_id=report.screen_id,
                daftar_run_id=report.daftar_run_id,
                summary=f"Top compound: {top.perturbation_label} (TWI={top.therapeutic_window_index:+.3f}, Bystander={top.bystander_toxicity:.3f}, Pareto={', '.join(report.pareto_candidate_ids)}).",
                result=report.model_dump(mode="json"),
            )

        if decision.intent == "audit_calibration":
            drug = str(args.get("drug", "Trametinib"))
            preset = str(args.get("preset", "thyroid_tumor_low_gpnmb"))
            dropout_rate = float(args.get("dropout_rate", 0.15))
            cell = profiles.get(preset, profiles["thyroid_tumor_low_gpnmb"])
            cand = _resolve_candidate(drug, library)
            auditor = CalibrationAuditor(workspace_dir=workspace_dir, backend=backend, decoder=decoder)
            audit_report = auditor.audit(
                cell=cell,
                perturbation=cand.perturbation,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                seed=seed,
                dropout_rate=dropout_rate,
            )
            return LabQueryResponse(
                decision=decision,
                artifact_type="audit",
                artifact_id=audit_report.audit_id,
                daftar_run_id=audit_report.daftar_run_id,
                summary=f"{audit_report.perturbation.label}: {audit_report.verdict} (Composite={audit_report.composite_calibration_score * 100:.1f}%, Shortcut Risk={audit_report.shortcut_ablation.risk_level}).",
                result=audit_report.model_dump(mode="json"),
            )

        sequencer = ClosedLoopSequencer(workspace_dir=workspace_dir, backend=backend, decoder=decoder)
        if decision.intent == "simulate_sequence":
            primer_cand = _resolve_candidate(str(args.get("primer", "Trametinib")), library)
            followup_cand = _resolve_candidate(str(args.get("followup", "IFNG")), library)
            compare_reverse = bool(args.get("compare_reverse", True))
            seq_report = sequencer.simulate_pair(
                primer=primer_cand,
                followup=followup_cand,
                target_cell=profiles["thyroid_tumor_low_gpnmb"],
                bystander_cell=profiles["healthy_bystander_epithelium"],
                compare_reverse=compare_reverse,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                seed=seed,
            )
        else:
            beam_width = max(1, min(6, int(args.get("beam_width", 3))))
            allow_repeat = bool(args.get("allow_repeat", True))
            seq_report = sequencer.plan(
                target_cell=profiles["thyroid_tumor_low_gpnmb"],
                bystander_cell=profiles["healthy_bystander_epithelium"],
                candidates=library,
                beam_width=beam_width,
                allow_repeat=allow_repeat,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                seed=seed,
            )

        top_seq = seq_report.results[0]
        return LabQueryResponse(
            decision=decision,
            artifact_type="sequence",
            artifact_id=seq_report.plan_id,
            daftar_run_id=seq_report.daftar_run_id,
            summary=f"Best sequence: {top_seq.primer_label} -> {top_seq.followup_label} (Cum. TWI={top_seq.cumulative_twi:+.3f}, Synergy={top_seq.priming_synergy_gain:+.3f}, Escapes={top_seq.n_unresolved_escapes}).",
            result=seq_report.model_dump(mode="json"),
        )