from __future__ import annotations

import hashlib
import re

from derman.preprocessing import (
    DEFAULT_TOP_N_GENES,
    compute_mean_global_profile,
    normalize_gene_symbol,
    rank_expressed_genes,
)
from derman.schema import (
    CellProfile,
    CompiledCellGemmaPrompt,
    PerturbationItem,
    PerturbationKind,
    PerturbationSpec,
    ResidualGeneShift,
)

# Fixed task preamble matching CellGemma's residual-DEG formulation.
# Users with local google/cellgemma-e4b can override via --preamble-file if needed.
DEFAULT_CELLGEMMA_PREAMBLE = (
    "Given the baseline gene expression profile of a human cell (Source), "
    "the experimental perturbation details, and the dataset-wide Mean Global prediction, "
    "predict the ranked list of residual differentially expressed genes (+GENE for upregulated, "
    "-GENE for downregulated) relative to the Mean Global prediction."
)

_FORBIDDEN_MARKERS = ("<|think|>", "<|system|>", "System:", "### System")
_RESIDUAL_TOKEN_RE = re.compile(r"([+-])([A-Za-z][A-Za-z0-9._-]{0,24})")


def format_perturbation_item(item: PerturbationItem) -> str:
    """Format one perturbation strictly according to CellGemma training conventions."""
    if item.kind == PerturbationKind.SMALL_MOLECULE:
        lines = [f"Drug name: {item.name.strip()}"]
        if item.smiles:
            lines.append(f"Drug SMILES: {item.smiles.strip()}")
        if item.concentration:
            lines.append(f"Concentration: {item.concentration.strip()}")
        return "\n".join(lines)

    if item.kind == PerturbationKind.GENE_KNOCKDOWN:
        body = (item.kg_sentence or item.target_gene or item.name).strip()
        return f"Gene knockdown: {body}"

    if item.kind == PerturbationKind.CYTOKINE:
        lines = [f"Cytokine: {item.name.strip()}"]
        if item.kg_sentence:
            lines.append(f"Protein context: {item.kg_sentence.strip()}")
        if item.concentration:
            lines.append(f"Concentration: {item.concentration.strip()}")
        return "\n".join(lines)

    return f"Treatment: {item.name.strip()}"


def format_perturbation_block(spec: PerturbationSpec) -> str:
    """Format single or combinatorial perturbations sequentially."""
    blocks = [format_perturbation_item(item) for item in spec.items]
    if spec.condition_note:
        blocks.append(f"Condition: {spec.condition_note.strip()}")
    return "\n".join(blocks)


def validate_compiled_prompt(formatted_prompt: str) -> None:
    """Enforce CellGemma's strict non-conversational section ordering and token guardrails."""
    for marker in _FORBIDDEN_MARKERS:
        if marker in formatted_prompt:
            raise ValueError(
                f"Forbidden conversational/thinking marker {marker!r} detected in CellGemma prompt."
            )

    if not formatted_prompt.startswith("<|turn>user\n"):
        raise ValueError("CellGemma prompt must start with '<|turn>user\\n'.")
    if not formatted_prompt.endswith("\n<|turn>model\n"):
        raise ValueError("CellGemma prompt must end with '\\n<|turn>model\\n'.")

    required_sections = ("Source:", "Mean Global prediction:", "Target:")
    positions: list[int] = []
    for sec in required_sections:
        pos = formatted_prompt.find(sec)
        if pos == -1:
            raise ValueError(f"Missing required CellGemma section: {sec!r}")
        positions.append(pos)

    if not (positions[0] < positions[1] < positions[2]):
        raise ValueError(
            "CellGemma sections out of order: expected Source: -> Mean Global prediction: -> Target:."
        )


def compile_cellgemma_prompt(
    cell: CellProfile,
    perturbation: PerturbationSpec,
    mean_delta_global: dict[str, float] | None = None,
    preamble: str = DEFAULT_CELLGEMMA_PREAMBLE,
    top_n_genes: int = DEFAULT_TOP_N_GENES,
) -> CompiledCellGemmaPrompt:
    """Compile a CellProfile + PerturbationSpec into a validated CellGemma prompt."""
    source_genes = rank_expressed_genes(cell.expression, top_n=top_n_genes)
    if not source_genes:
        raise ValueError(f"Cell profile {cell.cell_id!r} has no positively expressed genes.")

    if mean_delta_global:
        mean_global_expr = compute_mean_global_profile(cell.expression, mean_delta_global)
        mean_global_genes = rank_expressed_genes(mean_global_expr, top_n=top_n_genes)
    else:
        mean_global_genes = list(source_genes)

    pert_block = format_perturbation_block(perturbation)
    raw_prompt = (
        f"{preamble.strip()}\n"
        f"{pert_block}\n"
        f"Source: {' '.join(source_genes)}\n"
        f"Mean Global prediction: {' '.join(mean_global_genes)}\n"
        "Target:"
    )
    formatted_prompt = f"<|turn>user\n{raw_prompt}\n<|turn>model\n"
    validate_compiled_prompt(formatted_prompt)

    digest = hashlib.sha256(formatted_prompt.encode("utf-8")).hexdigest()
    return CompiledCellGemmaPrompt(
        raw_prompt=raw_prompt,
        formatted_prompt=formatted_prompt,
        source_genes=source_genes,
        mean_global_genes=mean_global_genes,
        prompt_sha256=digest,
    )


def parse_residual_tokens(output_text: str) -> list[ResidualGeneShift]:
    """Parse Stage 1 CellGemma '+GENE -GENE' stream into ordered, deduplicated ResidualGeneShifts."""
    # Stop at any Gemma 4 end-of-turn marker if the runtime leaked it
    cleaned = output_text.split("<turn|>")[0].split("<|turn>")[0]
    shifts: list[ResidualGeneShift] = []
    seen_genes: set[str] = set()

    for match in _RESIDUAL_TOKEN_RE.finditer(cleaned):
        sign, raw_gene = match.group(1), match.group(2)
        gene = normalize_gene_symbol(raw_gene)
        if gene in seen_genes:
            continue
        seen_genes.add(gene)
        shifts.append(
            ResidualGeneShift(
                rank=len(shifts) + 1,
                gene=gene,
                direction="up" if sign == "+" else "down",
                raw_token=f"{sign}{gene}",
            )
        )
    return shifts