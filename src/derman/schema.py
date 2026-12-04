from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class PerturbationKind(StrEnum):
    SMALL_MOLECULE = "small_molecule"
    GENE_KNOCKDOWN = "gene_knockdown"
    CYTOKINE = "cytokine"
    CLINICAL_TREATMENT = "clinical_treatment"


class PerturbationItem(BaseModel):
    """Single perturbation specification formatted strictly for CellGemma."""

    kind: PerturbationKind = PerturbationKind.SMALL_MOLECULE
    name: str = Field(..., min_length=1)
    smiles: str | None = None
    concentration: str | None = None
    kg_sentence: str | None = None
    target_gene: str | None = None


class PerturbationSpec(BaseModel):
    """One or more perturbations (supports combinatorial CellGemma prompts)."""

    items: list[PerturbationItem] = Field(..., min_length=1)
    condition_note: str | None = None

    @property
    def label(self) -> str:
        parts: list[str] = []
        for item in self.items:
            if item.concentration:
                parts.append(f"{item.name} ({item.concentration})")
            else:
                parts.append(item.name)
        return " + ".join(parts)


class CellProfile(BaseModel):
    """Preprocessed pseudobulk log1p human gene-expression profile."""

    cell_id: str
    cell_type: str
    tissue: str = "unknown"
    role: Literal["target", "bystander", "control"] = "target"
    n_cells_pseudobulked: int = Field(default=1, ge=1)
    expression: dict[str, float] = Field(default_factory=dict)
    top_genes: list[str] = Field(default_factory=list)


class CompiledCellGemmaPrompt(BaseModel):
    """Validated, template-locked CellGemma prompt ready for Stage 1 inference."""

    raw_prompt: str
    formatted_prompt: str
    source_genes: list[str]
    mean_global_genes: list[str]
    prompt_sha256: str


class ResidualGeneShift(BaseModel):
    """One ranked +GENE or -GENE token emitted by Stage 1 CellGemma."""

    rank: int = Field(..., ge=1)
    gene: str
    direction: Literal["up", "down"]
    raw_token: str


class GeneShiftSummary(BaseModel):
    """Decoded Stage 2 continuous shift for one gene."""

    gene: str
    baseline_expr: float
    mean_global_expr: float
    predicted_expr: float
    delta_vs_baseline: float
    residual_vs_mean_global: float
    log2_fc: float
    residual_rank: int | None = None


class DecoderSpec(BaseModel):
    """Metadata describing the Stage 2 ExpressionDecoder."""

    decoder_id: str
    mode: Literal["safetensors_mlp", "analytic_rank_decay"]
    dataset_name: str = "custom"
    local_dir: str | None = None
    n_mean_delta_genes: int = 0
    sha256: str = ""


class PerturbationPrediction(BaseModel):
    """Full Stage 1 + Stage 2 virtual-cell perturbation artifact."""

    prediction_id: str
    created_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    backend_model: str
    decoder_spec: DecoderSpec
    cell_id: str
    cell_type: str
    cell_role: Literal["target", "bystander", "control"] = "target"
    perturbation: PerturbationSpec
    temperature: float
    seed: int
    max_new_tokens: int
    prompt_sha256: str
    raw_output_text: str
    n_residual_tokens: int
    residual_shifts: list[ResidualGeneShift] = Field(default_factory=list)
    top_upregulated: list[GeneShiftSummary] = Field(default_factory=list)
    top_downregulated: list[GeneShiftSummary] = Field(default_factory=list)
    predicted_expression: dict[str, float] = Field(default_factory=dict)
    lfc_vs_baseline: dict[str, float] = Field(default_factory=dict)
    residual_gain_l2: float = 0.0
    daftar_run_id: str | None = None

    def save(self, workspace_dir: Path) -> Path:
        out_dir = workspace_dir / "predictions"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{self.prediction_id}.json"
        out_path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return out_path
    
    
class TherapeuticObjective(BaseModel):
    """On-target efficacy goals and healthy-bystander safety guardrails."""

    name: str = "antigen_sensitization"
    target_up_genes: list[str] = Field(default_factory=lambda: ["GPNMB", "HLA-A", "B2M"])
    target_down_genes: list[str] = Field(default_factory=lambda: ["MYC", "MKI67"])
    bystander_avoid_up_genes: list[str] = Field(
        default_factory=lambda: ["GPNMB", "DDIT3", "ATF4", "HMOX1"]
    )
    bystander_avoid_down_genes: list[str] = Field(
        default_factory=lambda: ["MYH7", "TNNT2", "BCL2"]
    )
    bystander_penalty_weight: float = Field(default=1.0, ge=0.0)


class CompoundCandidate(BaseModel):
    """One candidate perturbation entry in a screening library."""

    candidate_id: str
    perturbation: PerturbationSpec
    mechanism_class: str = "unclassified"


class GeneEnsembleStats(BaseModel):
    """Monte Carlo ensemble statistics for a single tracked gene."""

    gene: str
    mean_lfc: float
    std_lfc: float
    sign_consistency: float
    mean_predicted_expr: float


class CompoundWindowResult(BaseModel):
    """Paired Target vs. Healthy-Bystander screening result for one compound."""

    candidate_id: str
    perturbation_label: str
    mechanism_class: str
    n_replicates: int
    target_efficacy: float
    target_efficacy_std: float
    bystander_toxicity: float
    bystander_toxicity_std: float
    therapeutic_window_index: float
    target_rank_stability: float
    bystander_rank_stability: float
    is_pareto_optimal: bool = False
    target_gene_stats: list[GeneEnsembleStats] = Field(default_factory=list)
    bystander_gene_stats: list[GeneEnsembleStats] = Field(default_factory=list)
    target_prediction_ids: list[str] = Field(default_factory=list)
    bystander_prediction_ids: list[str] = Field(default_factory=list)


class TherapeuticWindowReport(BaseModel):
    """Saved multi-compound paired selectivity screen with Pareto frontier."""

    screen_id: str
    created_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    backend_model: str
    decoder_spec: DecoderSpec
    target_cell_id: str
    target_cell_type: str
    bystander_cell_id: str
    bystander_cell_type: str
    objective: TherapeuticObjective
    temperature: float
    n_replicates: int
    n_candidates: int
    pareto_candidate_ids: list[str] = Field(default_factory=list)
    results: list[CompoundWindowResult] = Field(default_factory=list)
    daftar_run_id: str | None = None

    def to_markdown(self) -> str:
        lines = [
            f"# derman Therapeutic-Window Screen ({self.screen_id})",
            "",
            f"- **Timestamp (UTC):** {self.created_utc}",
            f"- **Backend:** `{self.backend_model}` | **Decoder:** `{self.decoder_spec.decoder_id}`",
            f"- **Target Cell:** {self.target_cell_type} (`{self.target_cell_id}`)",
            f"- **Healthy Bystander:** {self.bystander_cell_type} (`{self.bystander_cell_id}`)",
            f"- **Monte Carlo Replicates:** {self.n_replicates} (`temperature={self.temperature}`)",
            f"- **Objective:** `{self.objective.name}` — "
            f"Target UP={self.objective.target_up_genes}, Target DOWN={self.objective.target_down_genes} | "
            f"Bystander Guardrails UP={self.objective.bystander_avoid_up_genes}, "
            f"DOWN={self.objective.bystander_avoid_down_genes}",
            f"- **daftar Run ID:** `{self.daftar_run_id}`",
            "",
            "## Ranked Therapeutic-Window Table",
            "",
            "| Rank | Candidate | Class | Target Efficacy | Bystander Shift | Window (TWI) | Stability | Pareto |",
            "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | :---: |",
        ]
        for idx, r in enumerate(self.results, start=1):
            star = "YES" if r.is_pareto_optimal else ""
            lines.append(
                f"| {idx} | {r.perturbation_label} | {r.mechanism_class} | "
                f"{r.target_efficacy:+.3f} (±{r.target_efficacy_std:.2f}) | "
                f"{r.bystander_toxicity:.3f} (±{r.bystander_toxicity_std:.2f}) | "
                f"**{r.therapeutic_window_index:+.3f}** | "
                f"{r.target_rank_stability * 100:.1f}% | {star} |"
            )
        lines.append("")
        return "\n".join(lines)

    def save(self, workspace_dir: Path) -> tuple[Path, Path]:
        out_dir = workspace_dir / "screens"
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / f"{self.screen_id}.json"
        md_path = out_dir / f"{self.screen_id}.md"
        json_path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        md_path.write_text(self.to_markdown(), encoding="utf-8")
        return json_path, md_path
    

class RegulonEdge(BaseModel):
    """Directed human TF -> target regulatory edge (+1 activation, -1 repression)."""

    tf: str
    target: str
    sign: Literal[1, -1]
    pathway: str = "general"


class RegulonEdgeCheck(BaseModel):
    """Concordance verdict for one active TF -> target pair in a prediction."""

    tf: str
    target: str
    expected_sign: Literal[1, -1]
    tf_lfc: float
    target_lfc: float
    concordant: bool
    pathway: str


class RegulonModuleCheck(BaseModel):
    """Coherence check across multiple co-regulated targets of the same TF."""

    tf: str
    pathway: str
    active_targets: list[str]
    n_aligned: int
    n_total: int
    coherence: float


class MeanShiftGainAudit(BaseModel):
    """Axis 1: Non-trivial signal above dataset mean shift and DMSO/vehicle null baseline."""

    baseline_residual_l2: float
    mean_shift_l2: float
    non_trivial_residual_fraction: float
    vehicle_overlap_jaccard: float
    vehicle_contrast_score: float
    score: float


class ShortcutAblationAudit(BaseModel):
    """Axis 2: Chemical-structure (SMILES) vs. drug-name text-memorization probe."""

    applicable: bool
    smiles_only_jaccard: float | None = None
    smiles_only_cosine: float | None = None
    smiles_only_retention: float | None = None
    name_only_jaccard: float | None = None
    name_only_cosine: float | None = None
    name_only_retention: float | None = None
    shortcut_risk_index: float = 0.0
    risk_level: Literal["LOW", "MODERATE", "HIGH", "N/A"] = "N/A"
    score: float


class DropoutSensitivityAudit(BaseModel):
    """Axis 3: Stability under simulated 10x gene dropout and near-tie rank swaps."""

    dropout_rate: float
    n_dropout_probes: int
    jitter_sigma: float
    dropout_jaccard: float
    dropout_cosine: float
    dropout_stability: float
    rank_jitter_jaccard: float
    rank_jitter_cosine: float
    rank_jitter_stability: float
    score: float


class RegulonConsistencyAudit(BaseModel):
    """Axis 4: Directional concordance with known human TF -> target causal regulons."""

    n_regulon_edges_loaded: int
    n_evaluated_edges: int
    n_concordant_edges: int
    edge_concordance: float | None = None
    n_evaluated_modules: int
    module_coherence: float | None = None
    edge_checks: list[RegulonEdgeCheck] = Field(default_factory=list)
    module_checks: list[RegulonModuleCheck] = Field(default_factory=list)
    score: float


class CalibrationAuditReport(BaseModel):
    """Full 4-axis falsification & calibration audit bundle logged in daftar."""

    audit_id: str
    created_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    backend_model: str
    decoder_spec: DecoderSpec
    cell_id: str
    cell_type: str
    perturbation: PerturbationSpec
    baseline_prediction_id: str
    temperature: float
    seed: int
    mean_shift_gain: MeanShiftGainAudit
    shortcut_ablation: ShortcutAblationAudit
    dropout_sensitivity: DropoutSensitivityAudit
    regulon_consistency: RegulonConsistencyAudit
    composite_calibration_score: float
    verdict: Literal["HIGH_CONFIDENCE", "MODERATE_VERIFY", "LOW_CONFIDENCE_FLAGGED"]
    warnings: list[str] = Field(default_factory=list)
    daftar_run_id: str | None = None

    def to_markdown(self) -> str:
        lines = [
            f"# derman Falsification & Calibration Audit ({self.audit_id})",
            "",
            f"- **Timestamp (UTC):** {self.created_utc}",
            f"- **Backend:** `{self.backend_model}` | **Decoder:** `{self.decoder_spec.decoder_id}`",
            f"- **Cell:** {self.cell_type} (`{self.cell_id}`)",
            f"- **Perturbation:** {self.perturbation.label}",
            f"- **Verdict:** **{self.verdict}** (Composite Calibration Score: **{self.composite_calibration_score * 100:.1f}%**)",
            f"- **daftar Run ID:** `{self.daftar_run_id}`",
            "",
            "## 4-Axis Scorecard",
            "",
            "| Axis | Score | Key Diagnostic |",
            "| :--- | ---: | :--- |",
            f"| 1. Mean-Shift & Vehicle Contrast | {self.mean_shift_gain.score * 100:.1f}% | "
            f"Residual L2={self.mean_shift_gain.baseline_residual_l2:.3f}, "
            f"DMSO Overlap={self.mean_shift_gain.vehicle_overlap_jaccard * 100:.1f}% |",
            f"| 2. SMILES vs. Name Shortcut | {self.shortcut_ablation.score * 100:.1f}% | "
            f"Risk={self.shortcut_ablation.risk_level}, "
            f"SMILES-only={f'{self.shortcut_ablation.smiles_only_retention * 100:.1f}%' if self.shortcut_ablation.smiles_only_retention is not None else 'N/A'}, "
            f"Name-only={f'{self.shortcut_ablation.name_only_retention * 100:.1f}%' if self.shortcut_ablation.name_only_retention is not None else 'N/A'} |",
            f"| 3. Dropout & Rank-Jitter Robustness | {self.dropout_sensitivity.score * 100:.1f}% | "
            f"Dropout({int(self.dropout_sensitivity.dropout_rate * 100)}%)={self.dropout_sensitivity.dropout_stability * 100:.1f}%, "
            f"Jitter={self.dropout_sensitivity.rank_jitter_stability * 100:.1f}% |",
            f"| 4. TF-Regulon Consistency | {self.regulon_consistency.score * 100:.1f}% | "
            f"Edges={self.regulon_consistency.n_concordant_edges}/{self.regulon_consistency.n_evaluated_edges}, "
            f"Modules={self.regulon_consistency.n_evaluated_modules} |",
            "",
        ]
        if self.warnings:
            lines.append("## Falsification Warnings")
            lines.append("")
            for w in self.warnings:
                lines.append(f"- {w}")
            lines.append("")
        return "\n".join(lines)

    def save(self, workspace_dir: Path) -> tuple[Path, Path]:
        out_dir = workspace_dir / "audits"
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / f"{self.audit_id}.json"
        md_path = out_dir / f"{self.audit_id}.md"
        json_path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        md_path.write_text(self.to_markdown(), encoding="utf-8")
        return json_path, md_path
    
    
class EscapePathwayHit(BaseModel):
    """Compensatory survival or resistance marker tracked across a 2-step sequence."""

    pathway: str
    gene: str
    lfc_after_step1: float
    lfc_after_step2: float
    status: Literal["TRIGGERED_STEP1_PERSISTS", "TRIGGERED_STEP1_CLOSED", "EMERGED_STEP2"]


class ClosedLoopDriftMetrics(BaseModel):
    """Autoregressive state-drift and Stage 2 extrapolation diagnostics."""

    step1_l2_shift: float
    step2_l2_shift: float
    cumulative_l2_shift: float
    newly_induced_genes_step1: int
    relative_cumulative_shift: float
    extrapolation_risk: Literal["LOW", "MODERATE", "HIGH"]


class SequentialRegimenResult(BaseModel):
    """Paired Target + Bystander closed-loop 2-step regimen evaluation (A -> B)."""

    regimen_id: str
    primer_id: str
    primer_label: str
    followup_id: str
    followup_label: str
    step1_target_efficacy: float
    followup_alone_target_efficacy: float
    cumulative_target_efficacy: float
    priming_synergy_gain: float
    step1_bystander_toxicity: float
    cumulative_bystander_toxicity: float
    cumulative_twi: float
    order_asymmetry_twi: float | None = None
    is_pareto_optimal: bool = False
    escape_hits: list[EscapePathwayHit] = Field(default_factory=list)
    n_unresolved_escapes: int = 0
    drift: ClosedLoopDriftMetrics
    target_trajectory_genes: dict[str, list[float]] = Field(default_factory=dict)
    step1_prediction_id: str
    step2_prediction_id: str


class SequentialPlanReport(BaseModel):
    """Saved closed-loop 2-step sensitization plan or pair comparison logged in daftar."""

    plan_id: str
    created_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    backend_model: str
    decoder_spec: DecoderSpec
    target_cell_id: str
    target_cell_type: str
    bystander_cell_id: str
    bystander_cell_type: str
    objective: TherapeuticObjective
    beam_width: int
    temperature: float
    seed: int
    n_step1_candidates: int
    selected_primer_ids: list[str] = Field(default_factory=list)
    n_regimens_evaluated: int
    pareto_regimen_ids: list[str] = Field(default_factory=list)
    results: list[SequentialRegimenResult] = Field(default_factory=list)
    daftar_run_id: str | None = None

    def to_markdown(self) -> str:
        lines = [
            f"# derman Closed-Loop 2-Step Sensitization Plan ({self.plan_id})",
            "",
            f"- **Timestamp (UTC):** {self.created_utc}",
            f"- **Backend:** `{self.backend_model}` | **Decoder:** `{self.decoder_spec.decoder_id}`",
            f"- **Target Cell:** {self.target_cell_type} (`{self.target_cell_id}`)",
            f"- **Healthy Bystander:** {self.bystander_cell_type} (`{self.bystander_cell_id}`)",
            f"- **Beam Width:** {self.beam_width} | **Selected Primers:** {', '.join(self.selected_primer_ids)}",
            f"- **daftar Run ID:** `{self.daftar_run_id}`",
            "",
            "## Ranked Sequential Regimens (Drug A -> Drug B)",
            "",
            "| Rank | Sequence (A -> B) | Cum. Efficacy | Synergy Gain | Bystander Shift | Cum. TWI | Order Asym. | Escapes | Drift | Pareto |",
            "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |",
        ]
        for idx, r in enumerate(self.results, start=1):
            asym = f"{r.order_asymmetry_twi:+.3f}" if r.order_asymmetry_twi is not None else "—"
            star = "YES" if r.is_pareto_optimal else ""
            lines.append(
                f"| {idx} | {r.primer_label} -> {r.followup_label} | "
                f"{r.cumulative_target_efficacy:+.3f} | {r.priming_synergy_gain:+.3f} | "
                f"{r.cumulative_bystander_toxicity:.3f} | **{r.cumulative_twi:+.3f}** | "
                f"{asym} | {r.n_unresolved_escapes} | {r.drift.extrapolation_risk} | {star} |"
            )
        lines.append("")
        return "\n".join(lines)

    def save(self, workspace_dir: Path) -> tuple[Path, Path]:
        out_dir = workspace_dir / "sequences"
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / f"{self.plan_id}.json"
        md_path = out_dir / f"{self.plan_id}.md"
        json_path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        md_path.write_text(self.to_markdown(), encoding="utf-8")
        return json_path, md_path
    
class LabRouteDecision(BaseModel):
    """Structured tool-routing decision from FunctionGemma/Ollama or the deterministic router."""

    query: str
    intent: Literal[
        "predict_perturbation",
        "screen_therapeutic_window",
        "audit_calibration",
        "simulate_sequence",
        "plan_sequential_regimens",
    ]
    arguments: dict[str, object] = Field(default_factory=dict)
    router_backend: str = "deterministic_offline"
    fallback_reason: str | None = None
    explanation: str


class LabQueryResponse(BaseModel):
    """End-to-end result of routing and executing a natural-language biologist query."""

    decision: LabRouteDecision
    artifact_type: Literal["prediction", "screen", "audit", "sequence"]
    artifact_id: str
    daftar_run_id: str | None = None
    summary: str
    result: dict[str, object] = Field(default_factory=dict)


class WorkspaceArtifactItem(BaseModel):
    """Compact index entry for a saved JSON artifact in derman_workspace."""

    kind: Literal["predictions", "screens", "audits", "sequences"]
    artifact_id: str
    created_utc: str = ""
    label: str = ""
    daftar_run_id: str | None = None