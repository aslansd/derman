from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from derman.preprocessing import normalize_gene_symbol
from derman.schema import (
    RegulonConsistencyAudit,
    RegulonEdge,
    RegulonEdgeCheck,
    RegulonModuleCheck,
)


def default_human_regulons() -> list[RegulonEdge]:
    """Curated CollecTRI/DoRothEA-aligned human TF -> target sign graph for drug-perturbation auditing."""
    raw: list[tuple[str, str, int, str]] = [
        # Lysosomal / melanosomal antigen axis (relevant to CAR-T GPNMB sensitization)
        ("MITF", "GPNMB", 1, "lysosome_antigen"),
        ("MITF", "MLANA", 1, "lysosome_antigen"),
        ("MITF", "TYR", 1, "lysosome_antigen"),
        ("TFEB", "GPNMB", 1, "lysosome_antigen"),
        # MYC / proliferation axis
        ("MYC", "CCND1", 1, "proliferation"),
        ("MYC", "CDK4", 1, "proliferation"),
        ("MYC", "MKI67", 1, "proliferation"),
        ("MYC", "CDKN1A", -1, "proliferation"),
        # JAK-STAT1 / Interferon / MHC-I antigen presentation axis
        ("STAT1", "IRF1", 1, "interferon_mhc1"),
        ("STAT1", "HLA-A", 1, "interferon_mhc1"),
        ("STAT1", "HLA-B", 1, "interferon_mhc1"),
        ("STAT1", "B2M", 1, "interferon_mhc1"),
        ("STAT1", "TAP1", 1, "interferon_mhc1"),
        ("STAT1", "PSMB8", 1, "interferon_mhc1"),
        ("STAT1", "CXCL10", 1, "interferon_mhc1"),
        ("STAT1", "CD274", 1, "interferon_mhc1"),
        ("IRF1", "HLA-A", 1, "interferon_mhc1"),
        ("IRF1", "TAP1", 1, "interferon_mhc1"),
        ("IRF1", "PSMB8", 1, "interferon_mhc1"),
        ("IRF1", "CXCL10", 1, "interferon_mhc1"),
        # TP53 DNA-damage & apoptosis axis
        ("TP53", "CDKN1A", 1, "p53_apoptosis"),
        ("TP53", "BAX", 1, "p53_apoptosis"),
        ("TP53", "BCL2", -1, "p53_apoptosis"),
        # Integrated stress response / UPR axis
        ("ATF4", "DDIT3", 1, "er_stress"),
        ("ATF4", "HSPA5", 1, "er_stress"),
        ("ATF4", "HMOX1", 1, "er_stress"),
        # NRF2 oxidative stress axis
        ("NFE2L2", "HMOX1", 1, "oxidative_stress"),
        ("NFE2L2", "TXNRD1", 1, "oxidative_stress"),
        ("NFE2L2", "SOD2", 1, "oxidative_stress"),
        # Thyroid lineage transcription factor axis
        ("PAX8", "TG", 1, "thyroid_lineage"),
        ("PAX8", "TPO", 1, "thyroid_lineage"),
    ]
    return [
        RegulonEdge(
            tf=normalize_gene_symbol(tf),
            target=normalize_gene_symbol(target),
            sign=1 if sign >= 0 else -1,
            pathway=pathway,
        )
        for tf, target, sign, pathway in raw
    ]


def load_regulons(path: Path) -> list[RegulonEdge]:
    """Load custom TF -> target regulon sign edges from CSV (tf,target,sign[,pathway]) or JSON."""
    suffix = path.suffix.lower()
    if suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        return [
            RegulonEdge(
                tf=normalize_gene_symbol(item["tf"]),
                target=normalize_gene_symbol(item["target"]),
                sign=1 if int(item.get("sign", 1)) >= 0 else -1,
                pathway=str(item.get("pathway", "custom")),
            )
            for item in raw
        ]
    if suffix == ".csv":
        edges: list[RegulonEdge] = []
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                tf = (row.get("tf") or row.get("source") or "").strip()
                target = (row.get("target") or "").strip()
                if not tf or not target:
                    continue
                raw_sign = (row.get("sign") or row.get("mor") or "1").strip()
                sign_val = 1 if float(raw_sign) >= 0 else -1
                edges.append(
                    RegulonEdge(
                        tf=normalize_gene_symbol(tf),
                        target=normalize_gene_symbol(target),
                        sign=sign_val,
                        pathway=(row.get("pathway") or "custom").strip(),
                    )
                )
        return edges
    raise ValueError(f"Unsupported regulon file format: {path.suffix} (expected .csv or .json)")


def evaluate_regulon_consistency(
    lfc_map: dict[str, float],
    regulons: list[RegulonEdge] | None = None,
    min_abs_lfc: float = 0.15,
) -> RegulonConsistencyAudit:
    """Score direct TF -> target sign concordance and co-regulated module coherence."""
    edges = regulons if regulons is not None else default_human_regulons()
    norm_lfc = {normalize_gene_symbol(k): float(v) for k, v in lfc_map.items()}

    edge_checks: list[RegulonEdgeCheck] = []
    by_tf: dict[tuple[str, str], list[tuple[str, int, float]]] = defaultdict(list)

    for edge in edges:
        tf_val = norm_lfc.get(edge.tf, 0.0)
        tgt_val = norm_lfc.get(edge.target, 0.0)

        if abs(tgt_val) >= min_abs_lfc:
            by_tf[(edge.tf, edge.pathway)].append((edge.target, edge.sign, tgt_val))

        if abs(tf_val) >= min_abs_lfc and abs(tgt_val) >= min_abs_lfc:
            observed_sign = 1 if (tf_val * tgt_val) > 0 else -1
            concordant = observed_sign == edge.sign
            edge_checks.append(
                RegulonEdgeCheck(
                    tf=edge.tf,
                    target=edge.target,
                    expected_sign=edge.sign,
                    tf_lfc=round(tf_val, 4),
                    target_lfc=round(tgt_val, 4),
                    concordant=concordant,
                    pathway=edge.pathway,
                )
            )

    n_eval_edges = len(edge_checks)
    n_conc_edges = sum(1 for c in edge_checks if c.concordant)
    edge_concordance = (n_conc_edges / n_eval_edges) if n_eval_edges > 0 else None

    # Module coherence: when >= 2 targets of a TF shift, do their signs agree with one inferred TF direction?
    module_checks: list[RegulonModuleCheck] = []
    for (tf, pathway), items in sorted(by_tf.items()):
        if len(items) < 2:
            continue
        inferred_tf_votes = [1 if (sign * lfc) > 0 else -1 for _tgt, sign, lfc in items]
        pos_votes = sum(1 for v in inferred_tf_votes if v > 0)
        neg_votes = len(inferred_tf_votes) - pos_votes
        n_aligned = max(pos_votes, neg_votes)
        coherence = n_aligned / len(inferred_tf_votes)
        module_checks.append(
            RegulonModuleCheck(
                tf=tf,
                pathway=pathway,
                active_targets=[tgt for tgt, _s, _v in items],
                n_aligned=n_aligned,
                n_total=len(items),
                coherence=round(coherence, 4),
            )
        )

    module_coherence = (
        float(np.mean([m.coherence for m in module_checks])) if module_checks else None
    )

    if edge_concordance is not None and module_coherence is not None:
        score = 0.65 * edge_concordance + 0.35 * module_coherence
    elif edge_concordance is not None:
        score = edge_concordance
    elif module_coherence is not None:
        score = module_coherence
    else:
        # Neutral prior when no known regulon genes appeared in the top shifted set
        score = 0.5

    return RegulonConsistencyAudit(
        n_regulon_edges_loaded=len(edges),
        n_evaluated_edges=n_eval_edges,
        n_concordant_edges=n_conc_edges,
        edge_concordance=round(edge_concordance, 4) if edge_concordance is not None else None,
        n_evaluated_modules=len(module_checks),
        module_coherence=round(module_coherence, 4) if module_coherence is not None else None,
        edge_checks=edge_checks,
        module_checks=module_checks,
        score=round(float(score), 4),
    )