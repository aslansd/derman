from __future__ import annotations

from pathlib import Path

from derman.anndata_io import load_compound_library
from derman.backend import DeterministicMockCellGemma
from derman.decoder import ExpressionDecoder
from derman.preprocessing import build_demo_profiles
from derman.screener import TherapeuticWindowScreener


def test_therapeutic_window_screener_separates_selective_from_pantoxic(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    profiles = build_demo_profiles()
    screener = TherapeuticWindowScreener(
        workspace_dir=ws,
        backend=DeterministicMockCellGemma(),
        decoder=ExpressionDecoder.analytic(),
    )

    report = screener.screen(
        target_cell=profiles["thyroid_tumor_low_gpnmb"],
        bystander_cell=profiles["healthy_bystander_epithelium"],
        n_replicates=3,
        temperature=0.7,
        base_seed=0,
    )

    assert report.daftar_run_id is not None
    assert report.n_candidates == 6
    assert (ws / "screens" / f"{report.screen_id}.json").exists()
    md_path = ws / "screens" / f"{report.screen_id}.md"
    assert md_path.exists()
    assert "Ranked Therapeutic-Window Table" in md_path.read_text(encoding="utf-8")

    by_id = {r.candidate_id: r for r in report.results}
    tram = by_id["trametinib_0.5uM"]
    pano = by_id["panobinostat_0.5uM"]

    # Selective MEK inhibitor achieves higher therapeutic window and much lower bystander toxicity
    assert tram.target_efficacy > 1.0
    assert tram.bystander_toxicity < pano.bystander_toxicity - 0.5
    assert tram.therapeutic_window_index > pano.therapeutic_window_index
    assert tram.is_pareto_optimal is True
    assert 0.5 <= tram.target_rank_stability <= 1.0


def test_csv_compound_library_loader(tmp_path: Path) -> None:
    csv_path = tmp_path / "library.csv"
    csv_path.write_text(
        "candidate_id,name,smiles,concentration,mechanism_class\n"
        "c1,Trametinib,CN1C(=O)C,0.5 uM,MEK inhibitor\n"
        "c2,Panobinostat,CC1=CC=CC=C1,0.5 uM,HDAC inhibitor\n",
        encoding="utf-8",
    )
    loaded = load_compound_library(csv_path)
    assert len(loaded) == 2
    assert loaded[0].candidate_id == "c1"
    assert loaded[0].perturbation.items[0].name == "Trametinib"
    assert loaded[1].perturbation.items[0].concentration == "0.5 uM"