from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from derman.backend import DeterministicMockCellGemma
from derman.decoder import ExpressionDecoder
from derman.engine import PerturbationEngine
from derman.preprocessing import build_demo_profiles, pseudobulk_and_log1p
from derman.schema import PerturbationItem, PerturbationKind, PerturbationSpec
from derman.template import (
    compile_cellgemma_prompt,
    parse_residual_tokens,
    validate_compiled_prompt,
)


def test_pseudobulk_preprocessing_and_template_guardrails() -> None:
    counts = np.array([[10, 0, 50, 5], [30, 0, 150, 15]], dtype=np.float32)
    prof = pseudobulk_and_log1p(
        counts=counts,
        gene_names=["gpnmb", "deadgene", "myc", "hla-a"],
        cell_id="c1",
        cell_type="test_tumor",
        protein_coding_genes={"GPNMB", "MYC", "HLA-A"},
    )
    assert prof.n_cells_pseudobulked == 2
    assert prof.top_genes == ["MYC", "GPNMB", "HLA-A"]
    assert "DEADGENE" not in prof.expression

    spec = PerturbationSpec(
        items=[
            PerturbationItem(
                kind=PerturbationKind.SMALL_MOLECULE,
                name="Trametinib",
                smiles="CN1C(=O)C",
                concentration="0.5 uM",
            )
        ]
    )
    compiled = compile_cellgemma_prompt(cell=prof, perturbation=spec)
    assert compiled.formatted_prompt.startswith("<|turn>user\n")
    assert compiled.formatted_prompt.endswith("\n<|turn>model\n")
    assert "Drug SMILES: CN1C(=O)C" in compiled.formatted_prompt
    assert "Source: MYC GPNMB HLA-A" in compiled.formatted_prompt

    with pytest.raises(ValueError, match="Forbidden"):
        validate_compiled_prompt(compiled.formatted_prompt.replace("Target:", "<|think|>Target:"))


def test_parse_residual_tokens_and_safetensors_decoder_loader(tmp_path: Path) -> None:
    shifts = parse_residual_tokens("+GPNMB -MYC +gpnmb +HLA-A -CCND1 <turn|> +IGNORED")
    assert [s.raw_token for s in shifts] == ["+GPNMB", "-MYC", "+HLA-A", "-CCND1"]
    assert shifts[0].rank == 1 and shifts[0].direction == "up"
    assert shifts[1].rank == 2 and shifts[1].direction == "down"

    # Build a synthetic official-format ExpressionDecoder directory with safetensors MLP
    dec_dir = tmp_path / "decoders" / "demo_ds"
    dec_dir.mkdir(parents=True)
    (dec_dir / "config.json").write_text(json.dumps({"activation": "relu"}), encoding="utf-8")
    (dec_dir / "mean_delta_global.json").write_text(
        json.dumps({"GPNMB": 0.1, "MYC": -0.2}), encoding="utf-8"
    )
    save_file(
        {
            "net.0.weight": np.array([[0.5, 0.2, 0.1, 0.1], [0.3, -0.1, 0.2, 0.0]], dtype=np.float32),
            "net.0.bias": np.array([0.4, 0.2], dtype=np.float32),
            "net.2.weight": np.array([[0.8, 0.4]], dtype=np.float32),
            "net.2.bias": np.array([0.3], dtype=np.float32),
        },
        str(dec_dir / "model.safetensors"),
    )

    decoder = ExpressionDecoder.from_directory(dec_dir)
    assert decoder.spec.mode == "safetensors_mlp"
    assert decoder.spec.n_mean_delta_genes == 2

    pred, lfc, top_up, top_down, l2 = decoder.decode(
        baseline_expression={"GPNMB": 0.3, "MYC": 3.8, "HLA-A": 2.5},
        residual_shifts=shifts,
    )
    assert pred["GPNMB"] > 0.3
    assert pred["MYC"] < 3.8
    assert lfc["GPNMB"] > 0.0
    assert l2 > 0.0
    assert any(g.gene == "GPNMB" for g in top_up)
    assert any(g.gene == "MYC" for g in top_down)


def test_perturbation_engine_selectivity_and_daftar_logging(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    profiles = build_demo_profiles()
    engine = PerturbationEngine(
        workspace_dir=ws,
        backend=DeterministicMockCellGemma(),
        decoder=ExpressionDecoder.analytic(),
    )

    trametinib = PerturbationSpec(
        items=[
            PerturbationItem(
                kind=PerturbationKind.SMALL_MOLECULE,
                name="Trametinib",
                smiles="CN1C(=O)C",
                concentration="0.5 uM",
            )
        ]
    )

    res_tumor = engine.predict(
        cell=profiles["thyroid_tumor_low_gpnmb"],
        perturbation=trametinib,
        temperature=0.7,
        seed=0,
    )
    res_bystander = engine.predict(
        cell=profiles["healthy_bystander_epithelium"],
        perturbation=trametinib,
        temperature=0.7,
        seed=0,
    )

    assert res_tumor.daftar_run_id is not None
    assert (ws / "predictions" / f"{res_tumor.prediction_id}.json").exists()
    # Selective drug strongly elevates GPNMB in tumor while sparing healthy bystander
    assert res_tumor.lfc_vs_baseline["GPNMB"] > res_bystander.lfc_vs_baseline.get("GPNMB", 0.0) + 0.5
    assert res_tumor.lfc_vs_baseline["MYC"] < 0.0