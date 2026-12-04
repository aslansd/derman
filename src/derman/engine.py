from __future__ import annotations

import hashlib
from pathlib import Path

import daftar

from derman.backend import CellGemmaBackend
from derman.decoder import ExpressionDecoder
from derman.schema import CellProfile, PerturbationPrediction, PerturbationSpec
from derman.template import (
    DEFAULT_CELLGEMMA_PREAMBLE,
    compile_cellgemma_prompt,
    parse_residual_tokens,
)


class PerturbationEngine:
    """Runs two-stage CellGemma perturbation prediction with immutable daftar provenance."""

    def __init__(
        self,
        workspace_dir: Path,
        backend: CellGemmaBackend,
        decoder: ExpressionDecoder,
        preamble: str = DEFAULT_CELLGEMMA_PREAMBLE,
    ) -> None:
        self.workspace_dir = workspace_dir
        self.backend = backend
        self.decoder = decoder
        self.preamble = preamble

    def predict(
        self,
        cell: CellProfile,
        perturbation: PerturbationSpec,
        temperature: float = 0.7,
        max_new_tokens: int = 384,
        seed: int = 0,
        top_k_summary: int = 12,
        save: bool = True,
    ) -> PerturbationPrediction:
        compiled = compile_cellgemma_prompt(
            cell=cell,
            perturbation=perturbation,
            mean_delta_global=self.decoder.mean_delta_global,
            preamble=self.preamble,
        )

        digest = hashlib.sha256(
            f"{self.backend.model_id}|{self.decoder.spec.decoder_id}|"
            f"{compiled.prompt_sha256}|{temperature}|{max_new_tokens}|{seed}".encode()
        ).hexdigest()[:10]
        prediction_id = f"pred-{digest}"

        params = {
            "prediction_id": prediction_id,
            "backend_model": self.backend.model_id,
            "decoder_id": self.decoder.spec.decoder_id,
            "decoder_mode": self.decoder.spec.mode,
            "cell_id": cell.cell_id,
            "cell_type": cell.cell_type,
            "cell_role": cell.role,
            "perturbation": perturbation.label,
            "temperature": temperature,
            "max_new_tokens": max_new_tokens,
            "seed": seed,
            "prompt_sha256": compiled.prompt_sha256,
        }

        with daftar.track("derman.perturbation.predict", params=params, seed=seed) as run:
            if self.decoder.spec.local_dir:
                decoder_weights = Path(self.decoder.spec.local_dir) / "model.safetensors"
                if decoder_weights.exists():
                    run.add_input(str(decoder_weights))

            raw_output = self.backend.generate(
                compiled=compiled,
                perturbation=perturbation,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                seed=seed,
            )
            shifts = parse_residual_tokens(raw_output)
            pred_expr, lfc_map, top_up, top_down, residual_l2 = self.decoder.decode(
                baseline_expression=cell.expression,
                residual_shifts=shifts,
                top_k_summary=top_k_summary,
            )

            run.log_result("n_residual_tokens", len(shifts))
            run.log_result("residual_gain_l2", residual_l2)
            if top_up:
                run.log_result("top_up_gene", top_up[0].gene)
                run.log_result("top_up_log2_fc", top_up[0].log2_fc)
            if top_down:
                run.log_result("top_down_gene", top_down[0].gene)
                run.log_result("top_down_log2_fc", top_down[0].log2_fc)
            run_id = getattr(run, "run_id", None) or getattr(run, "id", None)

        artifact = PerturbationPrediction(
            prediction_id=prediction_id,
            backend_model=self.backend.model_id,
            decoder_spec=self.decoder.spec,
            cell_id=cell.cell_id,
            cell_type=cell.cell_type,
            cell_role=cell.role,
            perturbation=perturbation,
            temperature=temperature,
            seed=seed,
            max_new_tokens=max_new_tokens,
            prompt_sha256=compiled.prompt_sha256,
            raw_output_text=raw_output,
            n_residual_tokens=len(shifts),
            residual_shifts=shifts,
            top_upregulated=top_up,
            top_downregulated=top_down,
            predicted_expression=pred_expr,
            lfc_vs_baseline=lfc_map,
            residual_gain_l2=residual_l2,
            daftar_run_id=str(run_id) if run_id else None,
        )
        if save:
            artifact.save(self.workspace_dir)
        return artifact