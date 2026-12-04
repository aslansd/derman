# derman Architecture (Steps 1–5)

`derman` (`derman-cell`) is a modular, on-device virtual-cell perturbation, therapeutic-window selectivity, causal calibration, and sequential sensitization workstation built around **CellGemma (`google/cellgemma-e4b`)**. Heavy optional dependencies (`llama-cpp-python`, `mlx-lm`, `anndata`, `h5py`, `scipy`, `huggingface-hub`, `fastapi`, `uvicorn`) are lazy-imported inside backend, I/O, and server adapters so the core schema, preprocessing pipeline, strict template compiler, pure-NumPy Stage 2 `ExpressionDecoder`, screening/auditing/sequencing/routing engines, CLI, and `daftar` provenance layer stay lightweight and fast to test.

## 1. Module Layout

```text
derman/
├── pyproject.toml                   # Modular extras: [gguf], [mlx], [anndata], [ollama], [api], [all], [dev]
├── Dockerfile                       # Offline-capable container image serving the zero-CDN UI on port 8765
├── .dockerignore
├── README.md
├── docs/
│   └── ARCHITECTURE.md
├── src/derman/
│   ├── __init__.py                  # Package version (0.1.0)
│   ├── schema.py                    # Pydantic contracts for Steps 1–5 (predictions, screens, audits, sequences, router, artifacts)
│   ├── preprocessing.py             # Pseudobulk log1p, HGNC normalization, top-1000 ranking, mean_delta_global, demo presets
│   ├── template.py                  # Strict non-conversational CellGemma prompt compiler & +GENE/-GENE stream parser
│   ├── decoder.py                   # Stage 2 ExpressionDecoder (pure-NumPy safetensors MLP & analytic rank-decay fallback)
│   ├── backend.py                   # CellGemmaBackend ABC: DeterministicMockCellGemma, OllamaCellGemmaBackend, LlamaServerCellGemmaBackend, LlamaCppCellGemmaBackend, MLXCellGemmaBackend
│   ├── engine.py                    # PerturbationEngine: Stage 1 + Stage 2 orchestration + daftar provenance
│   ├── anndata_io.py                # Local .h5ad cohort inspection & pseudobulk ingestion + CSV/JSON/JSONL compound library loaders
│   ├── screener.py                  # TherapeuticWindowScreener: paired Target vs. Bystander screening, Monte Carlo stability, TWI, Pareto frontier
│   ├── regulons.py                  # Curated CollecTRI/DoRothEA-aligned human TF -> target sign graph + custom CSV/JSON loader + coherence scorer
│   ├── auditor.py                   # CalibrationAuditor: 4-axis falsification suite (mean-shift/DMSO, SMILES shortcut, dropout/jitter, TF-regulons)
│   ├── sequencer.py                 # ClosedLoopSequencer: s0 -> s1 -> s2 autoregressive feedback, pair order asymmetry, 2-step beam planner, escape & drift guardrails
│   ├── router.py                    # LabRouter: FunctionGemma/Ollama tool-calling router with deterministic offline fallback across 5 intents
│   ├── server.py                    # Localhost FastAPI server (10 HTTP routes, path-traversal guards, catalog & artifact browser)
│   ├── static/
│   │   └── index.html               # Zero-CDN 5-tab interactive workstation UI (HTML/CSS/inline SVG/JS)
│   └── cli.py                       # Typer CLI: fetch-gguf, fetch-decoder, compile-prompt, predict, inspect-h5ad, screen, audit, sequence, plan-sequence, ask, serve
└── tests/
    ├── test_step1_engine.py         # Preprocessing, prompt guardrails, residual parsing, safetensors MLP decoder, daftar logging
    ├── test_step2_screener.py       # Paired selectivity separation, Pareto frontier, Monte Carlo stability, CSV library loader
    ├── test_step3_auditor.py        # SMILES-grounded vs. name-memorization shortcut detection, dropout stability, regulon contradictions
    ├── test_step4_sequencer.py      # Closed-loop priming synergy, order asymmetry, beam planning, repeat-dosing escape & closure detection
    └── test_step5_server_ui.py      # Deterministic 5-intent routing, zero-CDN UI verification, end-to-end FastAPI API & traversal guards
```

## 2. Two-Stage Virtual-Cell Pipeline (Step 1)

### 2.1 Preprocessing & Mean Global Baseline (`src/derman/preprocessing.py`)

Given single-cell counts $C \in \mathbb{R}_{\ge 0}^{M \times G}$ for $M$ cells and $G$ genes (optionally filtered to human protein-coding HGNC symbols), `pseudobulk_and_log1p()` aggregates counts across the cell cluster, library-normalizes to $10^4$, and applies $\log(1 + x)$:

$$
x_g = \ln\left(1 + 10^4 \cdot \frac{\sum_{m=1}^{M} C_{m,g}}{\sum_{m=1}^{M}\sum_{g'=1}^{G} C_{m,g'}}\right)
$$

When a dataset-specific `mean_delta_global.json` vector $\bar{\delta} \in \mathbb{R}^G$ is supplied, the expected global baseline profile follows CellGemma's non-negativity rule:

$$
x_g^{\text{mg}} = \max\left(0, x_g + \bar{\delta}_g\right)
$$

Both `Source:` and `Mean Global prediction:` rank positively expressed genes descending by value (deterministic alphabetical tie-break) up to the top 1,000 genes.

### 2.2 Strict Non-Conversational Prompt Compiler (`src/derman/template.py`)

CellGemma-E4B is strictly non-conversational and degrades under chat system prompts or thinking markers. `compile_cellgemma_prompt()` enforces:

1. Exact Gemma 4 turn boundaries: starts with `<|turn>user\n` and ends with `\n<|turn>model\n` (omitting `<bos>` so GGUF/Ollama runtimes insert `<bos>` once without duplication).
2. Rejection of forbidden markers (`<|think|>`, `<|system|>`, `System:`, `### System`).
3. Monotonic section ordering: `preamble -> perturbation block -> Source: -> Mean Global prediction: -> Target:`.
4. SHA-256 prompt hashing (`prompt_sha256`) logged into `daftar` for exact reproducibility.

`parse_residual_tokens()` extracts ordered, deduplicated `+GENE` / `-GENE` shifts from Stage 1 output, stripping any leaked end-of-turn markers (`<turn|>`, `<|turn>`).

### 2.3 Stage 1 Backends (`src/derman/backend.py`)

All five backends share the `CellGemmaBackend.generate(compiled, perturbation, temperature, max_new_tokens, seed)` interface:

| Backend | Transport / Runtime | Key Engineering Detail |
| :--- | :--- | :--- |
| `DeterministicMockCellGemma` | In-process NumPy | Context-dependent pharmacology (selective MEK vs. pan-toxic HDAC vs. `IFNG` vs. `DMSO` null + state-dependent Step-2 adaptation) with seeded temperature-scaled rank jitter. |
| `OllamaCellGemmaBackend` | Loopback HTTP (`/api/generate`) | Sends `"raw": true`, `num_ctx=8192`, `temperature=0.7`, `top_k=64`, `top_p=0.95`, and Gemma 4 stop sequences to preserve `USER_DEFINED` gene tokenization on `hf.co/galinilin/cellgemma-e4b-GGUF:Q6_K`. |
| `LlamaServerCellGemmaBackend` | Loopback HTTP (`/completion`) | Zero-compile GGUF runner enforcing Google's exact sampler order (`["temperature", "top_k", "top_p"]`, $T=0.7$, $k=64$, $p=0.95$, `min_p=0.0`, `cache_prompt=True`). |
| `LlamaCppCellGemmaBackend` | In-process `llama-cpp-python` | Direct Metal GPU offload (`n_gpu_layers=-1`). |
| `MLXCellGemmaBackend` | In-process `mlx-lm` | Native Apple Silicon Metal inference. |

### 2.4 Stage 2 `ExpressionDecoder` (`src/derman/decoder.py`)

`ExpressionDecoder` runs strictly in NumPy + `safetensors` (zero resident PyTorch RAM) in two modes:

#### Mode 1: `safetensors_mlp` (`ExpressionDecoder.from_directory()`)

Loads official `decoders/<dataset>/` folders (`config.json`, `model.safetensors`, `mean_delta_global.json`), hashes `model.safetensors` for `daftar` input tracking, and evaluates the MLP forward pass while preserving sign agreement with the Stage 1 `+GENE` / `-GENE` token.

#### Mode 2: `analytic_rank_decay` (`ExpressionDecoder.analytic()`)

Fallback calibrated decay for custom cohorts without a dataset-specific MLP:

$$
\Delta_g^{\text{res}} = s_g \alpha \exp\left(-\frac{r_g - 1}{\tau}\right), \qquad \hat{x}_g = \max\left(0, x_g^{\text{mg}} + \Delta_g^{\text{res}}\right)
$$

with sign $s_g \in \lbrace +1, -1 \rbrace$, 1-based residual rank $r_g$, default $\alpha = 1.45$, and $\tau = 28.0$. Continuous shifts are reported on both $\log(1 + x)$ scale and linear-count $\log_2$ fold change:

$$
\text{LFC}_g = \log_2\left(\frac{\exp(\hat{x}_g) - 1 + 0.1}{\exp(x_g) - 1 + 0.1}\right)
$$

## 3. Therapeutic-Window Screener (Step 2)

`src/derman/anndata_io.py` lazy-imports `anndata` to inspect `.h5ad` cohorts (`inspect_h5ad_groups`) and pseudobulk any `obs[cell_type_col]` group (`load_cell_profile_from_h5ad`), alongside `.csv`, `.json`, and `.jsonl` compound library loaders.

`TherapeuticWindowScreener` (`src/derman/screener.py`) evaluates every candidate across $R$ Monte Carlo replicates ($T = 0.7$, seeds $s_0, \dots, s_0 + R - 1$) on paired **Target ($T$)** and **Healthy Bystander ($B$)** profiles under a `TherapeuticObjective` specifying upregulated target genes $\mathcal{G}_{\text{up}}^{T}$, downregulated target genes $\mathcal{G}_{\text{down}}^{T}$, bystander avoid-up genes $\mathcal{G}_{\text{avoid-up}}^{B}$, bystander avoid-down genes $\mathcal{G}_{\text{avoid-down}}^{B}$, and toxicity penalty weight $w_{\text{tox}}$:

$$
\text{Eff}_T = \frac{1}{\lvert \mathcal{G}_{\text{up}}^{T} \rvert + \lvert \mathcal{G}_{\text{down}}^{T} \rvert} \left(\sum_{g \in \mathcal{G}_{\text{up}}^{T}} \text{LFC}_g^{T} - \sum_{g \in \mathcal{G}_{\text{down}}^{T}} \text{LFC}_g^{T}\right)
$$

$$
\text{Tox}_B = \frac{1}{\lvert \mathcal{G}_{\text{avoid-up}}^{B} \rvert + \lvert \mathcal{G}_{\text{avoid-down}}^{B} \rvert} \left(\sum_{g \in \mathcal{G}_{\text{avoid-up}}^{B}} \max(0, \text{LFC}_g^{B}) + \sum_{g \in \mathcal{G}_{\text{avoid-down}}^{B}} \max(0, -\text{LFC}_g^{B})\right)
$$

$$
\text{TWI} = \overline{\text{Eff}}_T - w_{\text{tox}} \cdot \overline{\text{Tox}}_B
$$

* **Monte Carlo Rank Stability:** Mean pairwise signed top-$K$ ($K = 20$) Jaccard similarity across replicates, paired with per-gene LFC mean, standard deviation, and directional sign consistency.
* **Pareto Frontier:** Non-dominated candidates under simultaneous maximization of $\overline{\text{Eff}}_T$ and minimization of $\overline{\text{Tox}}_B$, exported as JSON + Markdown under `derman_workspace/screens/`.

## 4. 4-Axis Falsification & Calibration Suite (Step 3)

`CalibrationAuditor` (`src/derman/auditor.py`) and `src/derman/regulons.py` stress-test a baseline perturbation prediction $P_0$ across four orthogonal axes, using a combined similarity metric between any two predictions $P_a$ and $P_b$:

$$
S(P_a, P_b) = 0.5 \cdot J_{\text{signed}, K}(P_a, P_b) + 0.5 \cdot \max\left(0, \cos(\text{LFC}_a, \text{LFC}_b)\right)
$$

#### Axis 1 — Mean-Shift Gain & DMSO Vehicle Contrast

Computes the non-trivial residual fraction $f_{\text{res}}$ and runs a matched `DMSO (0.1%)` (`CS(=O)C`) vehicle control $P_{\text{veh}}$ on the same cell:

$$
f_{\text{res}} = \frac{\lVert \Delta^{\text{res}} \rVert_2}{\lVert \Delta^{\text{res}} \rVert_2 + \lVert x^{\text{mg}} - x \rVert_2}
$$

$$
\text{Score}_1 = \tanh\left(\frac{\lVert \Delta^{\text{res}} \rVert_2}{1.5}\right) \cdot \left(0.45 f_{\text{res}} + 0.55 \left(1 - J_{\text{signed}, K}(P_0, P_{\text{veh}})\right)\right)
$$

#### Axis 2 — SMILES-vs-Name Shortcut Ablation

For small molecules with SMILES, re-runs $P_{\text{SMILES}}$ (drug name blinded to `Compound_1`) and $P_{\text{name}}$ (SMILES stripped). Defines the shortcut risk index (`HIGH` if $R_{\text{shortcut}} \ge 0.45$ or $S(P_0, P_{\text{SMILES}}) < 0.25$) and scores:

$$
R_{\text{shortcut}} = \max\left(0, S(P_0, P_{\text{name}}) - S(P_0, P_{\text{SMILES}})\right)
$$

$$
\text{Score}_2 = \operatorname{clip}_{[0, 1]}\left(S(P_0, P_{\text{SMILES}}) \cdot \left(1 - 0.5 R_{\text{shortcut}}\right)\right)
$$

#### Axis 3 — Single-Cell Dropout & Near-Tie Rank Jitter

Simulates technical dropout (default 15% of non-housekeeping expressed genes zeroed across $N_{\text{drop}}$ seeds) and Gaussian `log1p` noise ($\sigma = 0.05$) perturbing near-tied ranks in `Source:`:

$$
\text{Score}_3 = 0.6 \overline{S}_{\text{dropout}} + 0.4 S_{\text{jitter}}
$$

#### Axis 4 — TF-Regulon Biological Consistency (`src/derman/regulons.py`)

Evaluates predictions against a curated 31-edge CollecTRI/DoRothEA-aligned human TF $\to$ target sign graph (`MITF`/`TFEB`, `MYC`, `STAT1`/`IRF1`, `TP53`, `ATF4`, `NFE2L2`, `PAX8`) or any custom CSV/JSON regulon table (`--regulons-file`). Combines direct edge concordance (0.65 weight) with multi-target module directional coherence (0.35 weight; neutral 0.5 prior when no regulon genes are active). An active edge with both $\lvert \text{LFC}_{\text{TF}} \rvert \ge 0.15$ and $\lvert \text{LFC}_{\text{target}} \rvert \ge 0.15$ is concordant when:

$$
\operatorname{sign}\left(\text{LFC}_{\text{TF}} \cdot \text{LFC}_{\text{target}}\right) = e_{\text{sign}}
$$

The composite calibration score averages all active axes and assigns a verdict (`HIGH_CONFIDENCE`, `MODERATE_VERIFY`, `LOW_CONFIDENCE_FLAGGED`) alongside explicit falsification warnings.

## 5. Closed-Loop 2-Step Sensitization Simulator (Step 4)

`ClosedLoopSequencer` (`src/derman/sequencer.py`) treats Stage 1 + Stage 2 as an autoregressive dynamical system over cellular expression states:

$$
s_0 \xrightarrow{A} s_1 = \operatorname{ReRank}\left(\operatorname{Decode}(s_0, A)\right) \xrightarrow{B} s_2 = \operatorname{Decode}(s_1, B)
$$

with a mirrored trajectory on the healthy bystander ($b_0 \xrightarrow{A} b_1 \xrightarrow{B} b_2$). Cumulative $\log_2$ fold changes are computed directly from baseline $s_0$ to final state $s_2$ (and $b_0$ to $b_2$).

#### Priming Synergy Gain & Order Asymmetry

$$
\text{Synergy}(A \to B) = \text{Eff}_{A \to B} - \max\left(\text{Eff}_A, \text{Eff}_B\right), \qquad \text{Asym}(A \to B) = \text{TWI}_{A \to B} - \text{TWI}_{B \to A}
$$

#### Compensatory Escape & Degeneracy Tracking

Monitors 7 resistance/escape markers (`CD274` immune checkpoint, `ABCB1` drug efflux, `BCL2` anti-apoptotic survival, `DDIT3`/`ATF4` ER-stress UPR, `VIM` EMT plasticity, `VEGFA` angiogenesis) across Step 1 and Step 2 (threshold $\tau_{\text{esc}} = 0.75$ in $\log_2\text{FC}$), classifying hits as `TRIGGERED_STEP1_CLOSED`, `TRIGGERED_STEP1_PERSISTS`, or `EMERGED_STEP2`.

#### Autoregressive Extrapolation Drift Guardrails

Computes step-wise and cumulative relative $L_2$ expression shift plus the count of newly induced zero-baseline genes entering $s_1$:

$$
\delta_{\text{rel}} = \frac{\lVert s_2 - s_0 \rVert_2}{\lVert s_0 \rVert_2}
$$

Flags `HIGH` risk when $\delta_{\text{rel}} > 0.65$ or more than 30 newly induced genes appear, `MODERATE` when $\delta_{\text{rel}} > 0.35$ or more than 10 newly induced genes appear, and `LOW` otherwise.

#### Two Execution Modes

`simulate_pair()` evaluates $A \to B$ and optional reverse $B \to A$ (4–8 forward passes), while `plan()` screens all Step-1 primers, selects the top `beam_width` primers by Step-1 $\text{TWI}$, expands all Step-2 follow-ups, computes the cumulative Pareto frontier, and persists JSON + Markdown plans.

## 6. Natural-Language Lab Router, Zero-CDN FastAPI Workstation UI & Packaging (Step 5)

### 6.1 FunctionGemma / Offline Lab Router (`src/derman/router.py`)

`LabRouter` shields biologists from raw CellGemma templates by mapping free-form requests onto five strictly validated tool schemas: `predict_perturbation`, `screen_therapeutic_window`, `audit_calibration`, `simulate_sequence`, and `plan_sequential_regimens`.

* **Optional Local FunctionGemma / Ollama Mode (`--use-ollama-router`):** Calls local loopback `/api/chat` (`temperature=0.0`) with flat JSON tool declarations (`TOOL_DECLARATIONS`) and validates the returned function name against `ALLOWED_INTENTS`.
* **Deterministic Offline Fallback:** Automatically parses compound names, cell-role cues (target vs. bystander), replicate counts, dropout percentages, sequence order cues (`followed by`, `->`), and beam widths whenever `--offline-router` is selected or the local Ollama router is unreachable or emits no valid tool call.

### 6.2 Localhost FastAPI Server (`src/derman/server.py`)

`create_app(...)` exposes typed Pydantic endpoints backed directly by Steps 1–5 engines and validates artifact IDs against `_SAFE_ID_RE` to block path traversal:

| Method & Route | Backing Engine | Purpose |
| :--- | :--- | :--- |
| `GET /` | Static asset loader | Serves bundled `src/derman/static/index.html` |
| `GET /api/health` | Runtime config | Liveness probe returning version, Stage 1 model, Stage 2 decoder, workspace path, and router defaults |
| `GET /api/catalog` | Demo/workspace loaders | Lists available cell presets, compound library entries, default therapeutic objective, and saved artifacts |
| `GET /api/artifacts/{kind}/{artifact_id}` | Workspace reader | Fetches saved JSON bundles across `predictions`, `screens`, `audits`, and `sequences` |
| `POST /api/h5ad/inspect` | `inspect_h5ad_groups` | Inspects local `.h5ad` dimensions and cell-type counts |
| `POST /api/predict` | `PerturbationEngine` | Runs single-perturbation Stage 1 + Stage 2 prediction |
| `POST /api/screen` | `TherapeuticWindowScreener` | Runs paired Target vs. Healthy-Bystander Monte Carlo screen & Pareto ranking |
| `POST /api/audit` | `CalibrationAuditor` | Runs 4-axis falsification & calibration audit |
| `POST /api/sequence` | `ClosedLoopSequencer` | Runs single-pair (`A -> B` / `B -> A`) or library-wide 2-step beam planning |
| `POST /api/ask` | `LabRouter` | Routes and executes natural-language queries, returning both the routing decision and downstream artifact |

### 6.3 Zero-CDN Interactive Workbench (`src/derman/static/index.html`) & Containerization

* **Air-Gapped Single-File UI:** Contains zero external `<script>`, `<link>`, font, or CDN URLs (enforced by `tests/test_step5_server_ui.py`), organizing workflows across five tabs (**1. Therapeutic Window** with inline SVG Pareto frontier scatter plot, **2. Falsification Audit** with 4-axis gauge cards and warning box, **3. 2-Step Sequencer** with $s_0 \to s_1 \to s_2$ SVG trajectory sparklines and escape-pathway list, **4. Single Perturbation** with diverging $\log_2\text{FC}$ bar chart and raw token stream, and **5. Workspace & `daftar`** clickable artifact browser) beneath a top **Ask derman** natural-language bar.
* **Packaging & Docker:** `pyproject.toml` (`hatchling`) bundles `src/derman/static/index.html` inside wheels and sdists, and `Dockerfile` installs `.[api]` on `python:3.12-slim` exposing port `8765` for bind-mounted local workspaces.

## 7. Provenance & Workspace Layout

Every CLI command and Web UI action wraps execution in `daftar.track(...)` and persists reproducible artifacts under `derman_workspace/`:

```text
derman_workspace/
├── predictions/     # derman.perturbation.predict                -> pred-<hash>.json
├── screens/         # derman.screen.therapeutic_window           -> screen-<hash>.{json,md}
├── audits/          # derman.audit.calibration                   -> audit-<hash>.{json,md}
└── sequences/       # derman.sequence.{simulate_pair,plan_beam}  -> seq[plan]-<hash>.{json,md}
```

When official Stage 2 `ExpressionDecoder` directories are used, `model.safetensors` is registered via `run.add_input(...)` so every prediction, screen, audit, and sequential plan carries verifiable cryptographic input lineage in `.daftar/`.