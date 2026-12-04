from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np

from derman.preprocessing import DEFAULT_TOP_N_GENES, pseudobulk_and_log1p
from derman.schema import (
    CellProfile,
    CompoundCandidate,
    PerturbationItem,
    PerturbationKind,
    PerturbationSpec,
)


def inspect_h5ad_groups(
    h5ad_path: Path,
    cell_type_col: str = "cell_type",
) -> dict[str, Any]:
    """Summarize cell types, cell counts, and gene count in a local .h5ad dataset."""
    try:
        import anndata as ad
    except ImportError as exc:
        raise ImportError(
            'anndata is required to read .h5ad files. Install with: uv sync --extra anndata'
        ) from exc

    adata = ad.read_h5ad(str(h5ad_path), backed="r")
    try:
        obs_cols = list(adata.obs.columns)
        counts: dict[str, int] = {}
        if cell_type_col in adata.obs.columns:
            vc = adata.obs[cell_type_col].astype(str).value_counts()
            counts = {str(k): int(v) for k, v in vc.items()}
        return {
            "path": str(h5ad_path),
            "n_obs": int(adata.n_obs),
            "n_vars": int(adata.n_vars),
            "obs_columns": obs_cols,
            "cell_type_col": cell_type_col,
            "cell_type_counts": counts,
        }
    finally:
        if getattr(adata, "file", None) is not None:
            adata.file.close()


def load_cell_profile_from_h5ad(
    h5ad_path: Path,
    cell_type_value: str,
    cell_type_col: str = "cell_type",
    role: Literal["target", "bystander", "control"] = "target",
    tissue: str = "h5ad_cohort",
    layer: str | None = None,
    gene_symbol_col: str | None = None,
    protein_coding_genes: set[str] | None = None,
    already_log1p: bool = False,
    top_n: int = DEFAULT_TOP_N_GENES,
) -> CellProfile:
    """Pseudobulk all cells matching obs[cell_type_col] == cell_type_value into a CellProfile."""
    try:
        import anndata as ad
    except ImportError as exc:
        raise ImportError(
            'anndata is required to read .h5ad files. Install with: uv sync --extra anndata'
        ) from exc

    adata = ad.read_h5ad(str(h5ad_path))
    if cell_type_col not in adata.obs.columns:
        raise ValueError(
            f"Column {cell_type_col!r} not found in {h5ad_path.name} obs columns: "
            f"{list(adata.obs.columns)}"
        )

    mask = adata.obs[cell_type_col].astype(str).to_numpy() == str(cell_type_value)
    if not np.any(mask):
        available = sorted(adata.obs[cell_type_col].astype(str).unique().tolist())
        raise ValueError(
            f"Cell type {cell_type_value!r} not found in {cell_type_col!r}. "
            f"Available: {available[:12]}"
        )

    sub = adata[mask]
    mat = sub.layers[layer] if (layer is not None and layer in sub.layers) else sub.X
    if hasattr(mat, "toarray"):
        dense = np.asarray(mat.toarray(), dtype=np.float64)
    else:
        dense = np.asarray(mat, dtype=np.float64)

    if gene_symbol_col is not None and gene_symbol_col in sub.var.columns:
        gene_names = [str(g) for g in sub.var[gene_symbol_col].tolist()]
    else:
        gene_names = [str(g) for g in sub.var_names.tolist()]

    safe_id = f"{h5ad_path.stem}:{cell_type_value}".replace(" ", "_").lower()
    return pseudobulk_and_log1p(
        counts=dense,
        gene_names=gene_names,
        cell_id=safe_id,
        cell_type=cell_type_value,
        tissue=tissue,
        role=role,
        protein_coding_genes=protein_coding_genes,
        top_n=top_n,
        already_log1p=already_log1p,
    )


def build_demo_compound_library() -> list[CompoundCandidate]:
    """Curated demo panel contrasting selective CAR-T sensitizers vs. pan-toxic & inert drugs."""
    return [
        CompoundCandidate(
            candidate_id="trametinib_0.5uM",
            mechanism_class="MEK1/2 inhibitor (selective)",
            perturbation=PerturbationSpec(
                items=[
                    PerturbationItem(
                        kind=PerturbationKind.SMALL_MOLECULE,
                        name="Trametinib",
                        smiles="CC1=C2C(=C(N(C1=O)C)NC3=C(C=C(C=C3)I)F)C(=O)N(C(=O)N2C4=CC(=CC=C4)NC(=O)C)C5CC5",
                        concentration="0.5 uM",
                    )
                ]
            ),
        ),
        CompoundCandidate(
            candidate_id="selumetinib_1uM",
            mechanism_class="MEK1/2 inhibitor (selective)",
            perturbation=PerturbationSpec(
                items=[
                    PerturbationItem(
                        kind=PerturbationKind.SMALL_MOLECULE,
                        name="Selumetinib",
                        smiles="CN1C=NC2=C1C=C(C(=C2F)NC3=C(C=C(C=C3)Br)Cl)C(=O)NOCCO",
                        concentration="1.0 uM",
                    )
                ]
            ),
        ),
        CompoundCandidate(
            candidate_id="panobinostat_0.5uM",
            mechanism_class="Pan-HDAC inhibitor (broad toxicity)",
            perturbation=PerturbationSpec(
                items=[
                    PerturbationItem(
                        kind=PerturbationKind.SMALL_MOLECULE,
                        name="Panobinostat",
                        smiles="CC1=C(C2=CC=CC=C2N1)CCNCC3=CC=C(C=C3)C=CC(=O)NO",
                        concentration="0.5 uM",
                    )
                ]
            ),
        ),
        CompoundCandidate(
            candidate_id="vorinostat_2uM",
            mechanism_class="Pan-HDAC inhibitor (broad toxicity)",
            perturbation=PerturbationSpec(
                items=[
                    PerturbationItem(
                        kind=PerturbationKind.SMALL_MOLECULE,
                        name="Vorinostat",
                        smiles="C1=CC=C(C=C1)NC(=O)CCCCCCC(=O)NO",
                        concentration="2.0 uM",
                    )
                ]
            ),
        ),
        CompoundCandidate(
            candidate_id="ifng_10ng",
            mechanism_class="Cytokine (MHC-I immune priming)",
            perturbation=PerturbationSpec(
                items=[
                    PerturbationItem(
                        kind=PerturbationKind.CYTOKINE,
                        name="IFNG",
                        kg_sentence="IFNG encodes interferon gamma, activating JAK-STAT1 and MHC class I antigen presentation.",
                        concentration="10 ng/mL",
                    )
                ]
            ),
        ),
        CompoundCandidate(
            candidate_id="metformin_10uM",
            mechanism_class="Metabolic control (off-pathway)",
            perturbation=PerturbationSpec(
                items=[
                    PerturbationItem(
                        kind=PerturbationKind.SMALL_MOLECULE,
                        name="Metformin",
                        smiles="CN(C)C(=N)NC(=N)N",
                        concentration="10 uM",
                    )
                ]
            ),
        ),
    ]


def load_compound_library(path: Path) -> list[CompoundCandidate]:
    """Load a local CSV or JSON/JSONL compound library into CompoundCandidate objects."""
    suffix = path.suffix.lower()
    if suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        return [CompoundCandidate.model_validate(item) for item in raw]
    if suffix == ".jsonl":
        return [
            CompoundCandidate.model_validate_json(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if suffix == ".csv":
        out: list[CompoundCandidate] = []
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader):
                name = (row.get("name") or row.get("drug") or "").strip()
                if not name:
                    continue
                kind_str = (row.get("kind") or "small_molecule").strip().lower()
                item = PerturbationItem(
                    kind=PerturbationKind(kind_str),
                    name=name,
                    smiles=(row.get("smiles") or "").strip() or None,
                    concentration=(row.get("concentration") or row.get("conc") or "").strip() or None,
                    kg_sentence=(row.get("kg_sentence") or "").strip() or None,
                )
                cid = (row.get("candidate_id") or f"cand_{idx + 1}_{name.lower()}").strip()
                out.append(
                    CompoundCandidate(
                        candidate_id=cid,
                        mechanism_class=(row.get("mechanism_class") or "library").strip(),
                        perturbation=PerturbationSpec(items=[item]),
                    )
                )
        return out
    raise ValueError(f"Unsupported library format: {path.suffix} (expected .csv, .json, or .jsonl)")