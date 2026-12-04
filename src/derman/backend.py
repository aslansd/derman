from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from derman.schema import CompiledCellGemmaPrompt, PerturbationSpec

_STOP_SEQUENCES = ["<turn|>", "<|turn>", "<eos>"]


class CellGemmaBackend(ABC):
    """Unified Stage 1 generation interface for CellGemma-E4B."""

    model_id: str

    @abstractmethod
    def generate(
        self,
        compiled: CompiledCellGemmaPrompt,
        perturbation: PerturbationSpec,
        temperature: float = 0.7,
        max_new_tokens: int = 384,
        seed: int = 0,
    ) -> str:
        """Return raw '+GENE -GENE ...' residual token stream from Stage 1."""


class DeterministicMockCellGemma(CellGemmaBackend):
    """Offline pharmacology-grounded mock CellGemma for fast tests and M1 workflow verification.

    Encodes cell-context-dependent drug programs (selective CAR-T sensitizers vs.
    pan-toxic stress inducers vs. inert compounds) plus temperature-scaled rank jitter.
    """

    def __init__(self) -> None:
        self.model_id = "mock-cellgemma-e4b-micro"

    def generate(
        self,
        compiled: CompiledCellGemmaPrompt,
        perturbation: PerturbationSpec,
        temperature: float = 0.7,
        max_new_tokens: int = 384,
        seed: int = 0,
    ) -> str:
        src_list = compiled.source_genes
        src_set = set(src_list[:60])
        is_tumor_like = ("PAX8" in src_set or "TG" in src_set or "BRAF" in src_set) and (
            "MYH7" not in src_set
        )
        is_bystander_like = "MYH7" in src_set or "MLANA" in src_set or "EPCAM" in src_set

        def _rank_of(gene: str) -> int:
            return src_list.index(gene) if gene in src_list else 999

        # Adapted post-Step-1 states detected strictly from re-ranked Source cell sentences
        is_mek_primed_tumor = (
            is_tumor_like
            and ("MYC" in src_set)
            and _rank_of("MYC") >= 10
            and _rank_of("TFEB") < 25
            and _rank_of("GPNMB") < 28
        )
        is_ifng_adapted_tumor = (
            is_tumor_like
            and _rank_of("STAT1") < 20
            and _rank_of("IRF1") < 22
            and _rank_of("CXCL10") < 32
        )

        pert_text = " ".join(
            f"{it.name} {it.smiles or ''} {it.kg_sentence or ''}".lower()
            for it in perturbation.items
        )

        # Base gene-effect scores (+ upregulated, - downregulated)
        scores: dict[str, float] = {}

        def _add(mapping: dict[str, float]) -> None:
            for g, v in mapping.items():
                scores[g] = scores.get(g, 0.0) + v

        # 1a. High-potency selective MEK1/2 inhibitor (Trametinib — SMILES-grounded)
        if any(k in pert_text for k in ("trametinib", "mek", "cn1c(=o)", "n(c1=o)c")):
            if is_mek_primed_tumor:
                # Repeated MEK dosing: diminishing returns + compensatory efflux/survival escape
                _add(
                    {
                        "ABCB1": 2.4,
                        "BCL2": 1.9,
                        "GPNMB": 0.6,
                        "MYC": -0.5,
                    }
                )
            elif is_ifng_adapted_tumor:
                # Post-IFNG tumor: STAT1/PD-L1 state blunts MEK antigen induction
                _add(
                    {
                        "GPNMB": 1.5,
                        "TFEB": 1.2,
                        "MYC": -1.7,
                        "CCND1": -1.5,
                        "MKI67": -1.3,
                        "CD274": 0.4,
                    }
                )
            elif is_tumor_like:
                _add(
                    {
                        "GPNMB": 3.4,
                        "TFEB": 2.3,
                        "MITF": 1.9,
                        "HLA-A": 2.1,
                        "B2M": 1.8,
                        "TAP1": 1.5,
                        "MYC": -2.9,
                        "CCND1": -2.5,
                        "MKI67": -2.2,
                        "CDK4": -1.7,
                    }
                )
            elif is_bystander_like:
                _add(
                    {
                        "CCND1": -0.7,
                        "CDKN1A": 0.55,
                        "HSPA5": 0.35,
                    }
                )
            else:
                _add({"GPNMB": 1.6, "MYC": -1.4, "HLA-A": 1.1})

        # 1b. Moderate-potency selective MEK1/2 inhibitor (Selumetinib)
        elif "selumetinib" in pert_text:
            if is_tumor_like:
                _add(
                    {
                        "GPNMB": 2.6,
                        "TFEB": 1.8,
                        "HLA-A": 1.6,
                        "MYC": -2.1,
                        "CCND1": -2.0,
                        "CDK4": -1.4,
                    }
                )
            elif is_bystander_like:
                _add(
                    {
                        "CCND1": -0.5,
                        "CDKN1A": 0.4,
                    }
                )
            else:
                _add({"GPNMB": 1.2, "MYC": -1.0})

        # 2. Pan-active HDAC / broad stress drug (raises GPNMB in BOTH tumor AND healthy tissue!)
        elif any(k in pert_text for k in ("panobinostat", "vorinostat", "bortezomib", "hdac")):
            _add(
                {
                    "GPNMB": 2.9 if is_tumor_like else 2.6,
                    "CDKN1A": 2.5,
                    "DDIT3": 2.8 if is_bystander_like else 2.1,
                    "ATF4": 2.3,
                    "HMOX1": 2.1,
                    "MYC": -2.4,
                    "BCL2": -1.8,
                    "MYH7": -2.0 if is_bystander_like else -0.2,
                }
            )

        # 3a. Cytokine / Interferon-gamma immune priming
        elif any(k in pert_text for k in ("ifng", "ifn-g", "interferon")):
            if is_mek_primed_tumor:
                # MEK-primed tumor synergizes with IFNG: strong antigen surge, low PD-L1 escape
                _add(
                    {
                        "GPNMB": 3.0,
                        "HLA-A": 2.8,
                        "B2M": 2.6,
                        "STAT1": 3.1,
                        "IRF1": 2.9,
                        "TAP1": 2.5,
                        "PSMB8": 2.2,
                        "CXCL10": 2.4,
                        "MYC": -1.4,
                        "MKI67": -1.2,
                    }
                )
            else:
                _add(
                    {
                        "STAT1": 3.3,
                        "IRF1": 3.1,
                        "HLA-A": 2.9,
                        "HLA-B": 2.7,
                        "B2M": 2.5,
                        "TAP1": 2.4,
                        "PSMB8": 2.2,
                        "CXCL10": 2.6,
                        "CD274": 1.8,
                        "GPNMB": 0.9 if is_tumor_like else 0.4,
                    }
                )
            
        # 3b. Vehicle / DMSO null control (mild nonspecific housekeeping drift only)
        elif any(k in pert_text for k in ("dmso", "vehicle", "untreated")):
            _add(
                {
                    "HSPA5": 0.45,
                    "HSP90AA1": 0.35,
                    "ACTB": 0.28,
                }
            )

        # 4. Gene knockdown or generic compound fallback driven deterministically by hash
        else:
            key_digest = hashlib.sha256(pert_text.encode("utf-8")).digest()
            rng_det = np.random.default_rng(int.from_bytes(key_digest[:8], "big"))
            pool = list(compiled.source_genes[:24]) or ["GPNMB", "MYC", "HLA-A", "CDKN1A", "STAT1"]
            chosen = rng_det.choice(pool, size=min(10, len(pool)), replace=False)
            for idx, gene in enumerate(chosen):
                mag = float(rng_det.uniform(0.6, 2.2))
                sign = 1.0 if idx % 2 == 0 else -1.0
                scores[str(gene)] = sign * mag

        # Seeded temperature jitter models CellGemma's temperature=0.7 sampling stochasticity
        seed_mix = int.from_bytes(
            hashlib.sha256(f"{compiled.prompt_sha256}|{seed}".encode()).digest()[:8], "big"
        )
        rng = np.random.default_rng(seed_mix)
        jitter_scale = max(0.0, float(temperature)) * 0.35

        ranked: list[tuple[float, str]] = []
        for gene, score in scores.items():
            noisy = score + float(rng.normal(0.0, jitter_scale)) if jitter_scale > 0 else score
            if abs(noisy) < 0.25:
                continue
            token = f"+{gene}" if noisy > 0 else f"-{gene}"
            ranked.append((abs(noisy), token))

        ranked.sort(key=lambda pair: (-pair[0], pair[1]))
        # Roughly 1 token per gene symbol in CellGemma's extended vocabulary
        max_genes = max(1, min(len(ranked), max_new_tokens))
        return " ".join(tok for _mag, tok in ranked[:max_genes])


class LlamaCppCellGemmaBackend(CellGemmaBackend):
    """On-device GGUF runner via llama-cpp-python (Apple M1 Metal GPU offload)."""

    def __init__(
        self,
        gguf_path: Path,
        n_ctx: int = 8192,
        n_gpu_layers: int = -1,
        verbose: bool = False,
    ) -> None:
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise ImportError(
                'llama-cpp-python is required for GGUF inference. '
                'Install with: uv sync --extra gguf'
            ) from exc

        if not gguf_path.exists():
            raise FileNotFoundError(f"GGUF model file not found: {gguf_path}")

        self.model_id = f"gguf/{gguf_path.name}"
        self._llm = Llama(
            model_path=str(gguf_path),
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            verbose=verbose,
        )

    def generate(
        self,
        compiled: CompiledCellGemmaPrompt,
        perturbation: PerturbationSpec,
        temperature: float = 0.7,
        max_new_tokens: int = 384,
        seed: int = 0,
    ) -> str:
        _ = perturbation
        self._llm.set_seed(int(seed))
        resp = self._llm(
            compiled.formatted_prompt,
            max_tokens=int(max_new_tokens),
            temperature=float(temperature),
            stop=_STOP_SEQUENCES,
            echo=False,
        )
        return str(resp["choices"][0]["text"]).strip()


class MLXCellGemmaBackend(CellGemmaBackend):
    """Native Apple Silicon 4-bit MLX runner via mlx-lm."""

    def __init__(self, model_dir: str | Path) -> None:
        try:
            import mlx_lm
        except ImportError as exc:
            raise ImportError(
                'mlx-lm is required for MLX inference on Apple Silicon. '
                'Install with: uv sync --extra mlx'
            ) from exc

        self.model_id = f"mlx/{Path(model_dir).name}"
        self._mlx_lm = mlx_lm
        self._model, self._tokenizer = mlx_lm.load(str(model_dir))

    def generate(
        self,
        compiled: CompiledCellGemmaPrompt,
        perturbation: PerturbationSpec,
        temperature: float = 0.7,
        max_new_tokens: int = 384,
        seed: int = 0,
    ) -> str:
        _ = perturbation
        import mlx.core as mx
        from mlx_lm.sample_utils import make_sampler

        mx.random.seed(int(seed))
        sampler = make_sampler(temp=float(temperature))
        text = self._mlx_lm.generate(
            self._model,
            self._tokenizer,
            prompt=compiled.formatted_prompt,
            max_tokens=int(max_new_tokens),
            sampler=sampler,
            verbose=False,
        )
        return str(text).strip()
    

class LlamaServerCellGemmaBackend(CellGemmaBackend):
    """Zero-compile GGUF runner calling a local llama.cpp llama-server /completion endpoint."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        model_label: str = "llama-server/cellgemma-e4b",
        timeout_s: float = 300.0,
    ) -> None:
        try:
            import httpx
        except ImportError as exc:
            raise ImportError(
                'httpx is required for llama-server inference. Install with: uv sync --extra api'
            ) from exc

        self.model_id = model_label
        self._base_url = base_url.rstrip("/")
        self._httpx = httpx
        self._timeout = timeout_s

    def generate(
        self,
        compiled: CompiledCellGemmaPrompt,
        perturbation: PerturbationSpec,
        temperature: float = 0.7,
        max_new_tokens: int = 384,
        seed: int = 0,
    ) -> str:
        _ = perturbation
        payload = {
            "prompt": compiled.formatted_prompt,
            "n_predict": int(max_new_tokens),
            "temperature": float(temperature),
            "top_k": 64,
            "top_p": 0.95,
            "min_p": 0.0,
            "samplers": ["temperature", "top_k", "top_p"],
            "seed": int(seed),
            "stop": _STOP_SEQUENCES,
            "cache_prompt": True,
        }
        resp = self._httpx.post(
            f"{self._base_url}/completion",
            json=payload,
            timeout=self._timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        return str(data.get("content", "")).strip()
    

class OllamaCellGemmaBackend(CellGemmaBackend):
    """Local Ollama runner using /api/generate in raw mode to preserve CellGemma's strict template."""

    def __init__(
        self,
        model_name: str = "hf.co/galinilin/cellgemma-e4b-GGUF:Q6_K",
        host: str = "http://127.0.0.1:11434",
        n_ctx: int = 8192,
        timeout_s: float = 300.0,
    ) -> None:
        try:
            import httpx
        except ImportError as exc:
            raise ImportError(
                'httpx is required for Ollama inference. Install with: uv sync --extra api'
            ) from exc

        self.model_id = f"ollama/{model_name}"
        self._model_name = model_name
        self._host = host.rstrip("/")
        self._n_ctx = int(n_ctx)
        self._httpx = httpx
        self._timeout = timeout_s

    def generate(
        self,
        compiled: CompiledCellGemmaPrompt,
        perturbation: PerturbationSpec,
        temperature: float = 0.7,
        max_new_tokens: int = 384,
        seed: int = 0,
    ) -> str:
        _ = perturbation
        payload = {
            "model": self._model_name,
            "prompt": compiled.formatted_prompt,
            "raw": True,
            "stream": False,
            "options": {
                "temperature": float(temperature),
                "top_k": 64,
                "top_p": 0.95,
                "min_p": 0.0,
                "num_predict": int(max_new_tokens),
                "num_ctx": self._n_ctx,
                "seed": int(seed),
                "stop": _STOP_SEQUENCES,
            },
        }
        resp = self._httpx.post(
            f"{self._host}/api/generate",
            json=payload,
            timeout=self._timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        return str(data.get("response", "")).strip()