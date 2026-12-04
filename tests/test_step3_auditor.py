from __future__ import annotations

from pathlib import Path

from derman.auditor import CalibrationAuditor
from derman.backend import DeterministicMockCellGemma
from derman.decoder import ExpressionDecoder
from derman.preprocessing import build_demo_profiles
from derman.regulons import evaluate_regulon_consistency, load_regulons
from derman.schema import PerturbationItem, PerturbationKind, PerturbationSpec


def test_calibration_auditor_passes_smiles_grounded_selective_drug(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    cell = build_demo_profiles()["thyroid_tumor_low_gpnmb"]
    auditor = CalibrationAuditor(
        workspace_dir=ws,
        backend=DeterministicMockCellGemma(),
        decoder=ExpressionDecoder.analytic(),
    )
    trametinib = PerturbationSpec(
        items=[
            PerturbationItem(
                kind=PerturbationKind.SMALL_MOLECULE,
                name="Trametinib",
                smiles="CC1=C2C(=C(N(C1=O)C)NC3=C(C=C(C=C3)I)F)C(=O)N(C(=O)N2C4=CC(=CC=C4)NC(=O)C)C5CC5",
                concentration="0.5 uM",
            )
        ]
    )

    report = auditor.audit(cell=cell, perturbation=trametinib, temperature=0.7, seed=0)

    assert report.daftar_run_id is not None
    assert (ws / "audits" / f"{report.audit_id}.json").exists()
    md_path = ws / "audits" / f"{report.audit_id}.md"
    assert md_path.exists()
    assert "4-Axis Scorecard" in md_path.read_text(encoding="utf-8")

    # SMILES-grounded drug retains signal when drug name is blinded
    assert report.shortcut_ablation.applicable is True
    assert report.shortcut_ablation.risk_level == "LOW"
    assert (report.shortcut_ablation.smiles_only_retention or 0.0) > 0.75

    # Strong contrast vs DMSO vehicle, robust to 15% dropout, and TF-regulon concordant
    assert report.mean_shift_gain.vehicle_contrast_score > 0.8
    assert report.dropout_sensitivity.dropout_stability > 0.7
    assert report.regulon_consistency.n_evaluated_edges >= 3
    assert report.regulon_consistency.edge_concordance == 1.0
    assert report.verdict == "HIGH_CONFIDENCE"


def test_calibration_auditor_catches_name_memorization_shortcut(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    cell = build_demo_profiles()["thyroid_tumor_low_gpnmb"]
    auditor = CalibrationAuditor(
        workspace_dir=ws,
        backend=DeterministicMockCellGemma(),
        decoder=ExpressionDecoder.analytic(),
    )
    # In mock backend, Panobinostat triggers on drug name but not on blinded SMILES -> shortcut!
    panobinostat = PerturbationSpec(
        items=[
            PerturbationItem(
                kind=PerturbationKind.SMALL_MOLECULE,
                name="Panobinostat",
                smiles="CC1=C(C2=CC=CC=C2N1)CCNCC3=CC=C(C=C3)C=CC(=O)NO",
                concentration="0.5 uM",
            )
        ]
    )

    report = auditor.audit(cell=cell, perturbation=panobinostat, temperature=0.7, seed=0)

    assert report.shortcut_ablation.applicable is True
    assert report.shortcut_ablation.risk_level == "HIGH"
    assert report.shortcut_ablation.shortcut_risk_index > 0.45
    assert any("shortcut" in w.lower() for w in report.warnings)
    assert report.verdict != "HIGH_CONFIDENCE"


def test_custom_regulon_loader_detects_directional_contradiction(tmp_path: Path) -> None:
    reg_csv = tmp_path / "regulons.csv"
    reg_csv.write_text(
        "tf,target,sign,pathway\n"
        "MITF,GPNMB,1,lysosome\n"
        "MYC,CCND1,1,proliferation\n",
        encoding="utf-8",
    )
    edges = load_regulons(reg_csv)
    assert len(edges) == 2

    # MITF goes UP (+2.0) while GPNMB goes DOWN (-1.5) -> contradicts +1 activation edge
    audit_res = evaluate_regulon_consistency(
        lfc_map={"MITF": 2.0, "GPNMB": -1.5, "MYC": -2.0, "CCND1": -1.8},
        regulons=edges,
    )
    assert audit_res.n_evaluated_edges == 2
    assert audit_res.n_concordant_edges == 1
    assert audit_res.edge_concordance == 0.5