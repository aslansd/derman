from __future__ import annotations

from pathlib import Path

from derman.anndata_io import build_demo_compound_library
from derman.backend import DeterministicMockCellGemma
from derman.decoder import ExpressionDecoder
from derman.preprocessing import build_demo_profiles
from derman.sequencer import ClosedLoopSequencer, detect_escape_pathways


def test_closed_loop_pair_shows_priming_synergy_and_order_asymmetry(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    profiles = build_demo_profiles()
    lib = {c.candidate_id: c for c in build_demo_compound_library()}
    sequencer = ClosedLoopSequencer(
        workspace_dir=ws,
        backend=DeterministicMockCellGemma(),
        decoder=ExpressionDecoder.analytic(),
    )

    report = sequencer.simulate_pair(
        primer=lib["trametinib_0.5uM"],
        followup=lib["ifng_10ng"],
        target_cell=profiles["thyroid_tumor_low_gpnmb"],
        bystander_cell=profiles["healthy_bystander_epithelium"],
        compare_reverse=True,
        temperature=0.7,
        seed=0,
    )

    assert report.daftar_run_id is not None
    assert (ws / "sequences" / f"{report.plan_id}.json").exists()
    md_path = ws / "sequences" / f"{report.plan_id}.md"
    assert md_path.exists()
    assert "Ranked Sequential Regimens" in md_path.read_text(encoding="utf-8")

    by_id = {r.regimen_id: r for r in report.results}
    tram_then_ifng = by_id["trametinib_0.5uM__to__ifng_10ng"]
    ifng_then_tram = by_id["ifng_10ng__to__trametinib_0.5uM"]

    # Trametinib -> IFNG exhibits genuine priming synergy over both single agents
    assert tram_then_ifng.priming_synergy_gain > 0.5
    assert tram_then_ifng.cumulative_twi > ifng_then_tram.cumulative_twi
    assert tram_then_ifng.order_asymmetry_twi is not None
    assert tram_then_ifng.order_asymmetry_twi > 0.2

    # IFNG-first sequence triggers persistent PD-L1 (CD274) immune checkpoint escape
    assert any(
        h.gene == "CD274" and h.status == "TRIGGERED_STEP1_PERSISTS"
        for h in ifng_then_tram.escape_hits
    )
    assert len(tram_then_ifng.target_trajectory_genes["GPNMB"]) == 3
    assert tram_then_ifng.target_trajectory_genes["GPNMB"][2] > tram_then_ifng.target_trajectory_genes["GPNMB"][1]


def test_closed_loop_beam_planner_flags_repeat_escape_and_ranks_pareto(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    profiles = build_demo_profiles()
    sequencer = ClosedLoopSequencer(
        workspace_dir=ws,
        backend=DeterministicMockCellGemma(),
        decoder=ExpressionDecoder.analytic(),
    )

    report = sequencer.plan(
        target_cell=profiles["thyroid_tumor_low_gpnmb"],
        bystander_cell=profiles["healthy_bystander_epithelium"],
        beam_width=3,
        allow_repeat=True,
        temperature=0.7,
        seed=0,
    )

    assert report.daftar_run_id is not None
    assert report.beam_width == 3
    assert report.n_regimens_evaluated == 18
    assert report.results[0].regimen_id == "trametinib_0.5uM__to__ifng_10ng"
    assert report.results[0].is_pareto_optimal is True

    by_id = {r.regimen_id: r for r in report.results}
    repeat_tram = by_id["trametinib_0.5uM__to__trametinib_0.5uM"]
    assert any(
        h.gene == "ABCB1" and h.status == "EMERGED_STEP2" for h in repeat_tram.escape_hits
    )


def test_escape_pathway_closure_detection() -> None:
    hits = detect_escape_pathways(
        lfc_step1={"CD274": 1.6, "ABCB1": 0.1},
        lfc_cumulative={"CD274": 0.2, "ABCB1": 1.4},
        threshold=0.75,
    )
    by_gene = {h.gene: h for h in hits}
    assert by_gene["CD274"].status == "TRIGGERED_STEP1_CLOSED"
    assert by_gene["ABCB1"].status == "EMERGED_STEP2"