# derman

**derman** (Azerbaijani: **dərman** · Turkish: **derman** · Persian: **درمان** *darmān* — *remedy, medicine, treatment*) is an on-device virtual-cell perturbation, therapeutic-window selectivity, causal calibration, and sequential sensitization workstation for **CellGemma (`google/cellgemma-e4b`)**, backed by immutable **`daftar`** scientific provenance tracking.

Designed specifically for air-gapped **16 GB Apple Silicon** workstations (and CUDA/CPU hosts), **derman** pairs quantized **CellGemma-E4B** (`ollama` raw mode, `llama-server` / `llama.cpp` Metal GGUF, or `mlx`) with a template-locked prompt compiler, a pure-NumPy/`safetensors` Stage 2 **`ExpressionDecoder`**, an optional local **FunctionGemma / Ollama** natural-language lab router, and a **zero-CDN localhost FastAPI workstation UI**. Proprietary patient single-cell RNA-seq profiles (`.h5ad`) never leave your machine, and every perturbation prompt hash, decoder checkpoint, random seed, falsification probe, and sequential rollout is logged in a reproducible `daftar` audit trail.

> **Research Use Only:** `derman` is a computational hypothesis-generation and auditing workstation for research use only. It is not intended for clinical diagnosis or patient treatment decisions.

---

## Core Capabilities (Steps 1–5)

| Step | Status | Capability |
| :--- | :--- | :--- |
| **1. Quantized CellGemma Engine & Provenance** | **Implemented** | Modular Stage 1 backends (`mock`, loopback `ollama` in raw mode, zero-compile `llama-server`, Metal `gguf`, Apple Silicon `mlx`), strict non-conversational CellGemma prompt compiler, NumPy/`safetensors` Stage 2 `ExpressionDecoder`, pseudobulk $\log(1+x)$ preprocessing, and `daftar` lineage logging. |
| **2. Therapeutic-Window Screener** | **Implemented** | Local `.h5ad` inspection and pseudobulk ingestion (`anndata`), CSV/JSON/JSONL compound library loading, paired target-cell vs. healthy-bystander virtual screening, Monte Carlo ($T = 0.7$) rank-stability uncertainty estimation, Therapeutic Window Index ($\text{TWI}$), and Pareto frontier JSON/Markdown export. |
| **3. Falsification & Calibration Suite** | **Implemented** | 4-axis perturbation falsification auditor (`derman audit`) evaluating (1) mean-shift gain & DMSO/vehicle contrast, (2) SMILES-vs-drug-name shortcut ablation, (3) simulated 10x single-cell gene dropout & near-tie rank-jitter stability, and (4) CollecTRI/DoRothEA-aligned human TF-regulon directional concordance & module coherence with JSON/Markdown scorecards. |
| **4. Closed-Loop 2-Step Sensitization Simulator** | **Implemented** | Autoregressive closed-loop state feedback ($s_0 \xrightarrow{A} s_1 \xrightarrow{B} s_2$) paired with healthy-bystander tracking ($b_0 \xrightarrow{A} b_1 \xrightarrow{B} b_2$), single-pair order-asymmetry testing (`derman sequence`), library-wide 2-step beam planning (`derman plan-sequence`), priming synergy gain, compensatory survival/escape pathway detection (`CD274`, `ABCB1`, `BCL2`, `DDIT3`, `ATF4`, `VIM`, `VEGFA`), and closed-loop extrapolation drift guardrails. |
| **5. Zero-CDN Workstation UI & Lab Router** | **Implemented** | Localhost (`127.0.0.1`) FastAPI workstation (`derman serve`), self-contained zero-CDN HTML/CSS/SVG workbench (Pareto frontier scatter plot, 4-axis calibration gauge cards, $s_0 \to s_1 \to s_2$ trajectory sparklines, diverging $\log_2\text{FC}$ bar charts, `daftar` artifact history browser), optional local FunctionGemma/Ollama natural-language tool router (`derman ask` with deterministic offline fallback), and Docker containerization. |

---

## Hardware & Memory Profile (16 GB Apple M1)

`google/cellgemma-e4b` uses Gemma 4 E4B with Per-Layer Embeddings ($7.7\text{B}$–$8\text{B}$ total parameters, $\approx 4.5\text{B}$ effective parameters per token) and an extended $282\text{K}$ vocabulary containing $20{,}256$ dedicated single tokens for human protein-coding genes:

| Runtime / Quantization | Approx. Peak RAM ($4\text{K}$–$8\text{K}$ ctx) | 16 GB Apple M1 Feasibility |
| :--- | :--- | :--- |
| **BF16 / FP16** (raw PyTorch) | $\approx 17$–$18\text{ GB}$ | Swaps heavily or OOMs on $16\text{ GB}$ |
| **INT8 / `Q8_0`** (`llama.cpp` / MLX) | $\approx 8.5$–$12.7\text{ GB}$ | Tight on $16\text{ GB}$ (close heavy background apps) |
| **`Q6_K` GGUF (`ollama` raw / `llama-server`)** | $\approx 6.8$–$8.5\text{ GB}$ | **Recommended (verified on 16 GB M1)** — exact HF `USER_DEFINED` gene-token match via `galinilin/cellgemma-e4b-GGUF:Q6_K` |
| **INT4 / `Q4_K_M`** (`llama-server` / MLX) | $\approx 4.5$–$6.0\text{ GB}$ | Fits easily, though `Q6_K` preserves gene-rank fidelity much better |

Stage 2 (`ExpressionDecoder`) executes strictly in NumPy + `safetensors`, avoiding any resident PyTorch memory overhead during local screening, auditing, and closed-loop planning.

---

## Installation

`derman` (PyPI distribution: `derman-cell`) isolates optional runtimes into extras so the core CLI, template compiler, Stage 2 NumPy decoder, Therapeutic-Window Screener, Calibration Auditor, Closed-Loop Sequencer, and offline mock pharmacology simulator stay lightweight:

```bash
# Core CLI + deterministic offline mock CellGemma + httpx for Ollama/llama-server
uv sync --extra dev

# Local workstation UI (FastAPI/uvicorn) + .h5ad single-cell ingestion + dev tests
uv sync --extra api --extra anndata --extra dev

# Or add native Apple Silicon MLX inference (prebuilt arm64 Metal wheels)
uv sync --extra mlx --extra api --extra anndata --extra dev
```

Available extras: `gguf`, `mlx`, `anndata`, `ollama`, `api`, `all`, `dev`.

---

## Quickstart

### 1. Offline Verification, Router & Zero-CDN Workstation UI

All commands default to `--backend mock` (`mock-cellgemma-e4b-micro`) for instant, deterministic offline verification:

```bash
uv run --no-sync ruff check src tests
uv run --no-sync pytest -v

# Step 1: Compile and validate a strict template-locked CellGemma prompt
uv run --no-sync derman compile-prompt --drug Trametinib

# Step 1: Single-perturbation Stage 1 + Stage 2 prediction
uv run --no-sync derman predict --drug Trametinib --preset thyroid_tumor_low_gpnmb
uv run --no-sync derman predict --drug Panobinostat --preset healthy_bystander_epithelium

# Step 2: Paired Target vs. Healthy-Bystander therapeutic-window screen (3 Monte Carlo replicates)
uv run --no-sync derman screen --replicates 3 --temperature 0.7

# Step 3: 4-axis falsification & calibration audit (SMILES-grounded vs. name-memorization shortcut)
uv run --no-sync derman audit --drug Trametinib
uv run --no-sync derman audit \
  --drug Panobinostat \
  --smiles "CC1=C(C2=CC=CC=C2N1)CCNCC3=CC=C(C=C3)C=CC(=O)NO"

# Step 4: Closed-loop 2-step order-asymmetry & escape check + library beam search
uv run --no-sync derman sequence --primer Trametinib --followup IFNG
uv run --no-sync derman plan-sequence --beam-width 3

# Step 5: Natural-language lab router (offline deterministic or --use-ollama-router)
uv run --no-sync derman ask "Audit Panobinostat for SMILES shortcut risk"
uv run --no-sync derman ask "Simulate Trametinib followed by IFNG"

# Step 5: Launch the zero-CDN localhost workstation UI at http://127.0.0.1:8765
uv run --no-sync derman serve --backend mock --port 8765

# Inspect immutable scientific provenance
uv run --no-sync daftar list
```

### 2. Running Real Quantized CellGemma-E4B on a 16 GB Apple M1

#### Option A: Zero-Compile Local Ollama (Raw Mode, Recommended)

`derman` calls Ollama's `/api/generate` endpoint with `"raw": true` and `num_ctx=8192` so CellGemma's strict non-conversational turn template and $20{,}256$ `USER_DEFINED` gene tokens are preserved intact:

```bash
# 1. Pull the tokenizer-fixed Q6_K GGUF once (~6.8 GB), and optionally FunctionGemma for NL routing
ollama pull hf.co/galinilin/cellgemma-e4b-GGUF:Q6_K
ollama pull functiongemma

# 2. Run a real CellGemma-E4B prediction, 4-axis audit, and closed-loop 2-step sequence
uv run --no-sync derman predict \
  --backend ollama --drug Trametinib --preset thyroid_tumor_low_gpnmb --max-new-tokens 128

uv run --no-sync derman audit \
  --backend ollama --drug Trametinib --max-new-tokens 128 --dropout-probes 1

uv run --no-sync derman sequence \
  --backend ollama --primer Trametinib --followup IFNG --max-new-tokens 128

# 3. Launch the interactive UI backed directly by live CellGemma-E4B + FunctionGemma router
uv run --no-sync derman serve \
  --backend ollama \
  --use-ollama-router \
  --router-model functiongemma \
  --port 8765

# 4. Run a paired screen or 2-step beam plan on a local .h5ad patient cohort
uv run --no-sync derman plan-sequence \
  --h5ad path/to/patient_cohort.h5ad \
  --cell-type-col cell_type \
  --target-group "Tumor_Epithelial" \
  --bystander-group "Healthy_Epithelial" \
  --library path/to/compounds.csv \
  --beam-width 2 \
  --backend ollama
```

#### Option B: Local `llama-server` (Exact HF Sampler Order)

If you want `temperature=0.7` applied strictly before `top_k=64` and `top_p=0.95` to match Google DeepMind's exact benchmark sampler, serve the same GGUF with a native `arm64` `llama-server` binary and pass `--backend llama-server --server-url http://127.0.0.1:8080`.

#### Optional: Official Stage 2 `ExpressionDecoder`

```bash
uv pip install huggingface-hub
uv run --no-sync derman fetch-decoder --list
uv run --no-sync derman fetch-decoder --dataset norman
# Pass --decoder-dir decoders/decoders/norman to predict, screen, audit, sequence, plan-sequence, ask, or serve
```

### 3. Packaging & Docker

```bash
# Build sdist and wheel (bundles src/derman/static/index.html)
uv build

# Build and run the offline-capable container image
docker build -t derman:latest .
docker run --rm -p 8765:8765 \
  -v "$(pwd)/derman_workspace:/app/derman_workspace" \
  derman:latest
```

---

## Verified Local Benchmarks (Apple Silicon M1, 16 GB)

All $13$ automated unit and integration tests across Steps 1–5 cover preprocessing, strict template guardrails, residual parsing, `safetensors` MLP decoding, paired selectivity screening, Pareto frontier ranking, CSV library loading, SMILES-vs-name shortcut ablation, dropout/jitter stability, TF-regulon contradictions, closed-loop priming synergy, order asymmetry, compensatory escape detection, deterministic lab routing, zero-CDN HTML verification, and end-to-end FastAPI workstation endpoints (`uv run --no-sync pytest -v`).

### Step 2: Offline Mock Therapeutic-Window Screen (`screen-537e01cbd9`, `daftar: r-4b22a31c`)

| Rank | Candidate | Mechanism Class | Target Efficacy | Bystander Shift | Window ($\text{TWI}$) | Stability | Pareto |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| 1 | Trametinib ($0.5\;\mu\text{M}$) | MEK1/2 inhibitor (selective) | $+2.197$ ($\pm 0.01$) | $0.000$ ($\pm 0.00$) | **$+2.197$** | $100.0\%$ | **YES** |
| 2 | Selumetinib ($1.0\;\mu\text{M}$) | MEK1/2 inhibitor (selective) | $+1.489$ ($\pm 0.03$) | $0.000$ ($\pm 0.00$) | **$+1.489$** | $100.0\%$ | |
| 3 | IFNG ($10\;\text{ng/mL}$) | Cytokine (MHC-I immune priming) | $+1.284$ ($\pm 0.02$) | $0.353$ ($\pm 0.00$) | **$+0.930$** | $100.0\%$ | |
| 4 | Metformin ($10\;\mu\text{M}$) | Metabolic control (off-pathway) | $-0.350$ ($\pm 0.01$) | $0.000$ ($\pm 0.00$) | **$-0.350$** | $100.0\%$ | |
| 5 | Vorinostat ($2.0\;\mu\text{M}$) | Pan-HDAC inhibitor (broad toxicity) | $+1.091$ ($\pm 0.01$) | $2.288$ ($\pm 0.02$) | **$-1.197$** | $91.7\%$ | |
| 6 | Panobinostat ($0.5\;\mu\text{M}$) | Pan-HDAC inhibitor (broad toxicity) | $+1.071$ ($\pm 0.02$) | $2.297$ ($\pm 0.02$) | **$-1.226$** | $100.0\%$ | |

### Step 3: 4-Axis Falsification & Calibration Audits (Mock + Live `CellGemma-E4B Q6_K`)

| Run / Audit ID (`daftar`) | Backend & Drug | Mean-Shift & DMSO | SMILES vs. Name | Dropout & Jitter | TF-Regulon | Composite / Verdict |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `audit-8813d71c1a` (`r-6df92f6b`) | Mock · Trametinib | $99.0\%$ | $99.9\%$ (`LOW`) | $97.9\%$ | $100.0\%$ ($5/5$) | **$99.2\%$ · `HIGH_CONFIDENCE`** |
| `audit-1030d58b01` (`r-89f664e6`) | Mock · Panobinostat | $98.0\%$ | $7.9\%$ (`HIGH`) | $92.7\%$ | $100.0\%$ ($3/3$) | **$74.7\%$ · `MODERATE_VERIFY`** |
| `audit-cadb12bf0f` (`r-e9a5c670`) | **Live Ollama `CellGemma-E4B Q6_K`** · Trametinib ($40$-gene preset) | $98.1\%$ | $18.4\%$ (`HIGH`) | $29.5\%$ | $50.0\%$ ($0/0$) | **$49.0\%$ · `LOW_CONFIDENCE_FLAGGED`** |

### Step 4: Closed-Loop 2-Step Sensitization Plans (Mock + Live `CellGemma-E4B Q6_K`)

| Run / Plan ID (`daftar`) | Backend & Mode | Top Pareto Sequence | Key Findings |
| :--- | :--- | :--- | :--- |
| `seq-f94f9d9830` (`r-4cbbe855`) | Mock · Pair (`Trametinib` $\leftrightarrow$ `IFNG`) | `Trametinib -> IFNG` | Strong priming synergy ($\approx +1.9$) and order asymmetry ($\approx +1.8$) with $0.000$ bystander shift and $0$ escapes; reverse `IFNG -> Trametinib` triggers persistent `CD274` (PD-L1) escape ($\text{step1} = +1.85$, $\text{cum} = +3.76$). |
| `seqplan-062113262d` (`r-46ca1b49`) | Mock · Beam Plan ($\text{beam} = 3$, $18$ regimens) | `Trametinib -> IFNG` | Ranks all $18$ sequences; catches emergent `ABCB1` ($+2.22$) & `BCL2` ($+2.32$) escape on repeated `Trametinib -> Trametinib` and ER-stress (`DDIT3`/`ATF4`) on HDAC follow-ups. |
| `seq-7951cc0cec` (`r-95d87834`) | **Live Ollama `CellGemma-E4B Q6_K`** · Pair ($128$ tok, $40$-gene preset) | `IFNG -> Trametinib` | Completes all $8$ closed-loop forward passes cleanly on $16\text{ GB}$ M1 and automatically flags `HIGH` autoregressive extrapolation drift on the truncated $40$-gene preset, reinforcing the requirement for full $\sim 1{,}000$-gene `.h5ad` inputs + matched Stage 2 decoders. |

---

## Architecture & Provenance

Every `derman` CLI command and Web UI action persists validated JSON (and Markdown for screens, audits, and sequential plans) artifacts under `derman_workspace/` (`predictions/`, `screens/`, `audits/`, `sequences/`) and logs an immutable `daftar` run (`derman.perturbation.predict`, `derman.screen.therapeutic_window`, `derman.audit.calibration`, `derman.sequence.simulate_pair`, `derman.sequence.plan_beam`). See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for mathematical definitions, regulon scoring, closed-loop dynamics, REST API contracts, and module architecture.

## License

Apache-2.0