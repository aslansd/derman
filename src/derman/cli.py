from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from derman.anndata_io import (
    build_demo_compound_library,
    inspect_h5ad_groups,
    load_cell_profile_from_h5ad,
    load_compound_library,
)
from derman.auditor import CalibrationAuditor
from derman.backend import (
    CellGemmaBackend,
    DeterministicMockCellGemma,
    LlamaCppCellGemmaBackend,
    LlamaServerCellGemmaBackend,
    MLXCellGemmaBackend,
    OllamaCellGemmaBackend,
)
from derman.decoder import ExpressionDecoder
from derman.engine import PerturbationEngine
from derman.preprocessing import build_demo_profiles, load_cell_profile_json
from derman.regulons import load_regulons
from derman.router import LabRouter
from derman.schema import (
    CellProfile,
    CompoundCandidate,
    PerturbationItem,
    PerturbationKind,
    PerturbationSpec,
    SequentialPlanReport,
    TherapeuticObjective,
)
from derman.screener import TherapeuticWindowScreener
from derman.sequencer import ClosedLoopSequencer
from derman.template import DEFAULT_CELLGEMMA_PREAMBLE, compile_cellgemma_prompt

app = typer.Typer(
    help="derman — On-device virtual-cell perturbation & selectivity auditor for CellGemma"
)
console = Console()

DEFAULT_WORKSPACE = Path("./derman_workspace")
DEFAULT_MODELS_DIR = Path("./models")
DEFAULT_DECODERS_DIR = Path("./decoders")


def _resolve_cell(cell_file: Path | None, preset: str) -> CellProfile:
    if cell_file is not None:
        return load_cell_profile_json(cell_file)
    demos = build_demo_profiles()
    if preset not in demos:
        console.print(
            f"[red]Unknown preset:[/red] {preset}. Available: {', '.join(sorted(demos))}"
        )
        raise typer.Exit(code=2)
    return demos[preset]


def _resolve_backend(
    backend: str,
    model_path: Path | None,
    n_ctx: int,
    server_url: str = "http://127.0.0.1:8080",
    ollama_model: str = "hf.co/galinilin/cellgemma-e4b-GGUF:Q6_K",
    ollama_host: str = "http://127.0.0.1:11434",
) -> CellGemmaBackend:
    if backend == "mock":
        return DeterministicMockCellGemma()
    if backend == "gguf":
        if model_path is None:
            console.print("[red]Provide --model-path <file.gguf> when using --backend gguf.[/red]")
            raise typer.Exit(code=2)
        return LlamaCppCellGemmaBackend(gguf_path=model_path, n_ctx=n_ctx)
    if backend == "mlx":
        if model_path is None:
            console.print("[red]Provide --model-path <mlx_dir> when using --backend mlx.[/red]")
            raise typer.Exit(code=2)
        return MLXCellGemmaBackend(model_dir=model_path)
    if backend == "llama-server":
        return LlamaServerCellGemmaBackend(base_url=server_url)
    if backend == "ollama":
        return OllamaCellGemmaBackend(
            model_name=ollama_model, host=ollama_host, n_ctx=n_ctx
        )
    console.print(
        f"[red]Unknown backend:[/red] {backend} (use mock | gguf | mlx | llama-server | ollama)"
    )
    raise typer.Exit(code=2)


def _resolve_decoder(decoder_dir: Path | None) -> ExpressionDecoder:
    if decoder_dir is not None:
        return ExpressionDecoder.from_directory(decoder_dir)
    return ExpressionDecoder.analytic()


@app.command()
def fetch_gguf(
    repo_id: Annotated[
        str, typer.Option("--repo-id", help="Hugging Face GGUF repository for CellGemma")
    ] = "galinilin/cellgemma-e4b-GGUF",
    quant: Annotated[
        str, typer.Option("--quant", help="Quantization tag to match (e.g. Q4_K_M, Q8_0)")
    ] = "Q4_K_M",
    out_dir: Annotated[Path, typer.Option("--out-dir")] = DEFAULT_MODELS_DIR,
    list_only: Annotated[bool, typer.Option("--list")] = False,
) -> None:
    """Online provisioning: download a 16GB-M1-friendly quantized CellGemma GGUF file."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    ggufs = sorted(f for f in api.list_repo_files(repo_id=repo_id) if f.lower().endswith(".gguf"))
    if list_only:
        console.print(f"[bold]Available GGUFs in {repo_id} ({len(ggufs)}):[/bold]")
        for item in ggufs:
            console.print(f"  - {item}")
        return

    matches = [f for f in ggufs if quant.lower() in f.lower()]
    chosen = matches[0] if matches else (ggufs[0] if ggufs else None)
    if chosen is None:
        console.print(f"[red]No .gguf files found in {repo_id}.[/red]")
        raise typer.Exit(code=2)

    out_dir.mkdir(parents=True, exist_ok=True)
    console.print(f"[yellow]Downloading[/yellow] [cyan]{repo_id}/{chosen}[/cyan] -> {out_dir}...")
    local_file = hf_hub_download(repo_id=repo_id, filename=chosen, local_dir=str(out_dir))
    console.print(f"[green]Done.[/green] Run with [cyan]--backend gguf --model-path {local_file}[/cyan]")


@app.command()
def fetch_decoder(
    dataset: Annotated[
        str, typer.Option("--dataset", "-d", help="Decoder subfolder under google/cellgemma-e4b/decoders/")
    ] = "norman",
    repo_id: Annotated[str, typer.Option("--repo-id")] = "google/cellgemma-e4b",
    out_dir: Annotated[Path, typer.Option("--out-dir")] = DEFAULT_DECODERS_DIR,
    list_only: Annotated[bool, typer.Option("--list")] = False,
) -> None:
    """Online provisioning: fetch an official CellGemma Stage 2 ExpressionDecoder + mean_delta_global."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    files = list(api.list_repo_files(repo_id=repo_id))
    datasets = sorted(
        {
            f.split("/")[1]
            for f in files
            if f.startswith("decoders/") and len(f.split("/")) >= 3
        }
    )
    if list_only:
        console.print(f"[bold]Official CellGemma ExpressionDecoders ({len(datasets)}):[/bold]")
        for ds in datasets:
            console.print(f"  - {ds}")
        return

    prefix = f"decoders/{dataset}/"
    target_files = [f for f in files if f.startswith(prefix)]
    if not target_files:
        console.print(
            f"[red]Decoder '{dataset}' not found.[/red] Available: {', '.join(datasets)}"
        )
        raise typer.Exit(code=2)

    out_dir.mkdir(parents=True, exist_ok=True)
    for rel in target_files:
        console.print(f"[yellow]Downloading[/yellow] [cyan]{rel}[/cyan]...")
        hf_hub_download(repo_id=repo_id, filename=rel, local_dir=str(out_dir))

    decoder_path = out_dir / "decoders" / dataset
    console.print(f"[green]Done.[/green] Pass [cyan]--decoder-dir {decoder_path}[/cyan]")


@app.command()
def compile_prompt(
    drug: Annotated[str, typer.Option("--drug", help="Drug / perturbation name")] = "Trametinib",
    smiles: Annotated[
        str | None, typer.Option("--smiles", help="Canonical SMILES string")
    ] = "CC1=C2C(=C(N(C1=O)C)NC3=C(C=C(C=C3)I)F)C(=O)N(C(=O)N2C4=CC(=CC=C4)NC(=O)C)C5CC5",
    concentration: Annotated[str | None, typer.Option("--conc")] = "0.5 uM",
    preset: Annotated[str, typer.Option("--preset")] = "thyroid_tumor_low_gpnmb",
    cell_file: Annotated[Path | None, typer.Option("--cell-file")] = None,
    decoder_dir: Annotated[Path | None, typer.Option("--decoder-dir")] = None,
) -> None:
    """Compile and validate an exact template-locked CellGemma prompt without running inference."""
    cell = _resolve_cell(cell_file, preset)
    decoder = _resolve_decoder(decoder_dir)
    spec = PerturbationSpec(
        items=[
            PerturbationItem(
                kind=PerturbationKind.SMALL_MOLECULE,
                name=drug,
                smiles=smiles,
                concentration=concentration,
            )
        ]
    )
    compiled = compile_cellgemma_prompt(
        cell=cell,
        perturbation=spec,
        mean_delta_global=decoder.mean_delta_global,
        preamble=DEFAULT_CELLGEMMA_PREAMBLE,
    )
    console.print(
        Panel(
            compiled.formatted_prompt,
            title=f"Validated CellGemma Prompt (sha256={compiled.prompt_sha256[:12]})",
        )
    )


@app.command()
def predict(
    drug: Annotated[str, typer.Option("--drug", help="Perturbation / drug name")] = "Trametinib",
    kind: Annotated[PerturbationKind, typer.Option("--kind")] = PerturbationKind.SMALL_MOLECULE,
    smiles: Annotated[
        str | None, typer.Option("--smiles")
    ] = "CC1=C2C(=C(N(C1=O)C)NC3=C(C=C(C=C3)I)F)C(=O)N(C(=O)N2C4=CC(=CC=C4)NC(=O)C)C5CC5",
    concentration: Annotated[str | None, typer.Option("--conc")] = "0.5 uM",
    kg_sentence: Annotated[str | None, typer.Option("--kg-sentence")] = None,
    preset: Annotated[str, typer.Option("--preset")] = "thyroid_tumor_low_gpnmb",
    cell_file: Annotated[Path | None, typer.Option("--cell-file")] = None,
    backend: Annotated[
        str, typer.Option("--backend", help="mock | gguf | mlx | llama-server | ollama")
    ] = "mock",
    model_path: Annotated[Path | None, typer.Option("--model-path")] = None,
    server_url: Annotated[str, typer.Option("--server-url")] = "http://127.0.0.1:8080",
    ollama_model: Annotated[
        str, typer.Option("--ollama-model")
    ] = "hf.co/galinilin/cellgemma-e4b-GGUF:Q6_K",
    ollama_host: Annotated[str, typer.Option("--ollama-host")] = "http://127.0.0.1:11434",
    decoder_dir: Annotated[Path | None, typer.Option("--decoder-dir")] = None,
    temperature: Annotated[float, typer.Option("--temperature", "-t")] = 0.7,
    max_new_tokens: Annotated[int, typer.Option("--max-new-tokens", "-m")] = 384,
    n_ctx: Annotated[int, typer.Option("--n-ctx")] = 8192,
    seed: Annotated[int, typer.Option("--seed")] = 0,
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
) -> None:
    """Run Stage 1 CellGemma + Stage 2 ExpressionDecoder and log provenance in daftar."""
    cell = _resolve_cell(cell_file, preset)
    runner = _resolve_backend(
        backend=backend,
        model_path=model_path,
        n_ctx=n_ctx,
        server_url=server_url,
        ollama_model=ollama_model,
        ollama_host=ollama_host,
    )
    decoder = _resolve_decoder(decoder_dir)
    spec = PerturbationSpec(
        items=[
            PerturbationItem(
                kind=kind,
                name=drug,
                smiles=smiles if kind == PerturbationKind.SMALL_MOLECULE else None,
                concentration=concentration,
                kg_sentence=kg_sentence,
            )
        ]
    )

    engine = PerturbationEngine(workspace_dir=workspace, backend=runner, decoder=decoder)
    pred = engine.predict(
        cell=cell,
        perturbation=spec,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        seed=seed,
    )

    console.print(
        Panel(
            f"[bold]Backend:[/bold] {pred.backend_model} | "
            f"[bold]Decoder:[/bold] {pred.decoder_spec.decoder_id} ({pred.decoder_spec.mode})\n"
            f"[bold]Cell:[/bold] {pred.cell_type} ({pred.cell_role}) | "
            f"[bold]Perturbation:[/bold] {pred.perturbation.label}\n"
            f"[bold]Residual Tokens:[/bold] {pred.n_residual_tokens} | "
            f"[bold]Residual L2 Gain:[/bold] {pred.residual_gain_l2:.4f} | "
            f"[bold]daftar:[/bold] {pred.daftar_run_id}",
            title=f"derman Virtual-Cell Prediction: {pred.prediction_id}",
        )
    )

    def _render_table(title: str, rows: list, color: str) -> None:
        tbl = Table(title=title)
        tbl.add_column("Rank", justify="right")
        tbl.add_column("Gene", style=f"bold {color}")
        tbl.add_column("Baseline", justify="right")
        tbl.add_column("Predicted", justify="right")
        tbl.add_column("Delta", justify="right")
        tbl.add_column("Log2 FC", justify="right", style=color)
        for item in rows[:8]:
            tbl.add_row(
                str(item.residual_rank or "—"),
                item.gene,
                f"{item.baseline_expr:.3f}",
                f"{item.predicted_expr:.3f}",
                f"{item.delta_vs_baseline:+.3f}",
                f"{item.log2_fc:+.2f}",
            )
        console.print(tbl)

    _render_table("Top Upregulated Genes", pred.top_upregulated, "green")
    _render_table("Top Downregulated Genes", pred.top_downregulated, "red")
    

def _parse_gene_csv(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [part.strip().upper() for part in raw.split(",") if part.strip()]


@app.command()
def inspect_h5ad(
    h5ad_path: Annotated[Path, typer.Argument(help="Local single-cell .h5ad dataset")],
    cell_type_col: Annotated[str, typer.Option("--cell-type-col")] = "cell_type",
) -> None:
    """Inspect cell types, cell counts, and gene dimensionality of a local .h5ad file."""
    info = inspect_h5ad_groups(h5ad_path=h5ad_path, cell_type_col=cell_type_col)
    console.print(
        Panel(
            f"[bold]File:[/bold] {info['path']}\n"
            f"[bold]Cells (obs):[/bold] {info['n_obs']} | [bold]Genes (vars):[/bold] {info['n_vars']}\n"
            f"[bold]obs columns:[/bold] {', '.join(info['obs_columns'][:12])}",
            title="derman AnnData (.h5ad) Cohort Inspector",
        )
    )
    if info["cell_type_counts"]:
        tbl = Table(title=f"Cell Types in obs[{cell_type_col!r}]")
        tbl.add_column("Cell Type", style="cyan")
        tbl.add_column("Cells", justify="right")
        for ct, cnt in info["cell_type_counts"].items():
            tbl.add_row(ct, str(cnt))
        console.print(tbl)


@app.command()
def screen(
    h5ad_path: Annotated[
        Path | None, typer.Option("--h5ad", help="Optional local .h5ad cohort file")
    ] = None,
    cell_type_col: Annotated[str, typer.Option("--cell-type-col")] = "cell_type",
    target_group: Annotated[
        str | None, typer.Option("--target-group", help="Target cell_type value inside --h5ad")
    ] = None,
    bystander_group: Annotated[
        str | None, typer.Option("--bystander-group", help="Healthy bystander cell_type inside --h5ad")
    ] = None,
    target_preset: Annotated[str, typer.Option("--target-preset")] = "thyroid_tumor_low_gpnmb",
    bystander_preset: Annotated[
        str, typer.Option("--bystander-preset")
    ] = "healthy_bystander_epithelium",
    library_file: Annotated[
        Path | None, typer.Option("--library", help="Optional CSV/JSON/JSONL compound library")
    ] = None,
    target_up: Annotated[str, typer.Option("--target-up")] = "GPNMB,HLA-A,B2M",
    target_down: Annotated[str, typer.Option("--target-down")] = "MYC,MKI67",
    bystander_avoid_up: Annotated[
        str, typer.Option("--bystander-avoid-up")
    ] = "GPNMB,DDIT3,ATF4,HMOX1",
    bystander_avoid_down: Annotated[
        str, typer.Option("--bystander-avoid-down")
    ] = "MYH7,TNNT2,BCL2",
    penalty_weight: Annotated[float, typer.Option("--penalty-weight")] = 1.0,
    replicates: Annotated[int, typer.Option("--replicates", "-r")] = 3,
    temperature: Annotated[float, typer.Option("--temperature", "-t")] = 0.7,
    max_new_tokens: Annotated[int, typer.Option("--max-new-tokens", "-m")] = 384,
    backend: Annotated[
        str, typer.Option("--backend", help="mock | gguf | mlx | llama-server | ollama")
    ] = "mock",
    model_path: Annotated[Path | None, typer.Option("--model-path")] = None,
    server_url: Annotated[str, typer.Option("--server-url")] = "http://127.0.0.1:8080",
    ollama_model: Annotated[
        str, typer.Option("--ollama-model")
    ] = "hf.co/galinilin/cellgemma-e4b-GGUF:Q6_K",
    ollama_host: Annotated[str, typer.Option("--ollama-host")] = "http://127.0.0.1:11434",
    decoder_dir: Annotated[Path | None, typer.Option("--decoder-dir")] = None,
    n_ctx: Annotated[int, typer.Option("--n-ctx")] = 8192,
    seed: Annotated[int, typer.Option("--seed")] = 0,
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
) -> None:
    runner = _resolve_backend(
        backend=backend,
        model_path=model_path,
        n_ctx=n_ctx,
        server_url=server_url,
        ollama_model=ollama_model,
        ollama_host=ollama_host,
    )
    """Run paired Target vs. Healthy-Bystander therapeutic-window virtual screening."""
    if h5ad_path is not None:
        if not target_group or not bystander_group:
            console.print(
                "[red]Provide both --target-group and --bystander-group when using --h5ad.[/red]"
            )
            raise typer.Exit(code=2)
        target_cell = load_cell_profile_from_h5ad(
            h5ad_path=h5ad_path,
            cell_type_value=target_group,
            cell_type_col=cell_type_col,
            role="target",
        )
        bystander_cell = load_cell_profile_from_h5ad(
            h5ad_path=h5ad_path,
            cell_type_value=bystander_group,
            cell_type_col=cell_type_col,
            role="bystander",
        )
    else:
        target_cell = _resolve_cell(None, target_preset)
        bystander_cell = _resolve_cell(None, bystander_preset)

    candidates = load_compound_library(library_file) if library_file is not None else None
    objective = TherapeuticObjective(
        target_up_genes=_parse_gene_csv(target_up),
        target_down_genes=_parse_gene_csv(target_down),
        bystander_avoid_up_genes=_parse_gene_csv(bystander_avoid_up),
        bystander_avoid_down_genes=_parse_gene_csv(bystander_avoid_down),
        bystander_penalty_weight=penalty_weight,
    )

    runner = _resolve_backend(
        backend=backend, model_path=model_path, n_ctx=n_ctx, server_url=server_url
    )
    decoder = _resolve_decoder(decoder_dir)
    screener = TherapeuticWindowScreener(
        workspace_dir=workspace,
        backend=runner,
        decoder=decoder,
    )
    report = screener.screen(
        target_cell=target_cell,
        bystander_cell=bystander_cell,
        candidates=candidates,
        objective=objective,
        n_replicates=replicates,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        base_seed=seed,
    )

    console.print(
        Panel(
            f"[bold]Target:[/bold] {report.target_cell_type} | "
            f"[bold]Bystander:[/bold] {report.bystander_cell_type}\n"
            f"[bold]Backend:[/bold] {report.backend_model} | "
            f"[bold]Replicates:[/bold] {report.n_replicates} (T={report.temperature}) | "
            f"[bold]Pareto Frontier:[/bold] {', '.join(report.pareto_candidate_ids)}\n"
            f"[bold]daftar:[/bold] {report.daftar_run_id}",
            title=f"derman Therapeutic-Window Screen: {report.screen_id}",
        )
    )

    tbl = Table(title="Paired Therapeutic-Window Ranking (Target Efficacy vs. Healthy Bystander)")
    tbl.add_column("Rank", justify="right")
    tbl.add_column("Candidate", style="bold cyan")
    tbl.add_column("Mechanism Class")
    tbl.add_column("Target Efficacy", justify="right", style="green")
    tbl.add_column("Bystander Shift", justify="right", style="red")
    tbl.add_column("Window (TWI)", justify="right", style="bold yellow")
    tbl.add_column("Stability", justify="right")
    tbl.add_column("Pareto", justify="center")
    for idx, r in enumerate(report.results, start=1):
        tbl.add_row(
            str(idx),
            r.perturbation_label,
            r.mechanism_class,
            f"{r.target_efficacy:+.3f} (±{r.target_efficacy_std:.2f})",
            f"{r.bystander_toxicity:.3f} (±{r.bystander_toxicity_std:.2f})",
            f"{r.therapeutic_window_index:+.3f}",
            f"{r.target_rank_stability * 100:.1f}%",
            "[bold green]*[/bold green]" if r.is_pareto_optimal else "",
        )
    console.print(tbl)
    

@app.command()
def audit(
    drug: Annotated[str, typer.Option("--drug", help="Drug / perturbation name")] = "Trametinib",
    kind: Annotated[PerturbationKind, typer.Option("--kind")] = PerturbationKind.SMALL_MOLECULE,
    smiles: Annotated[
        str | None, typer.Option("--smiles")
    ] = "CC1=C2C(=C(N(C1=O)C)NC3=C(C=C(C=C3)I)F)C(=O)N(C(=O)N2C4=CC(=CC=C4)NC(=O)C)C5CC5",
    concentration: Annotated[str | None, typer.Option("--conc")] = "0.5 uM",
    kg_sentence: Annotated[str | None, typer.Option("--kg-sentence")] = None,
    preset: Annotated[str, typer.Option("--preset")] = "thyroid_tumor_low_gpnmb",
    cell_file: Annotated[Path | None, typer.Option("--cell-file")] = None,
    h5ad_path: Annotated[Path | None, typer.Option("--h5ad")] = None,
    cell_type_col: Annotated[str, typer.Option("--cell-type-col")] = "cell_type",
    group: Annotated[str | None, typer.Option("--group", help="Cell type inside --h5ad")] = None,
    regulons_file: Annotated[
        Path | None, typer.Option("--regulons-file", help="Optional custom TF-regulon CSV/JSON")
    ] = None,
    dropout_rate: Annotated[float, typer.Option("--dropout-rate")] = 0.15,
    dropout_probes: Annotated[int, typer.Option("--dropout-probes")] = 2,
    jitter_sigma: Annotated[float, typer.Option("--jitter-sigma")] = 0.05,
    backend: Annotated[
        str, typer.Option("--backend", help="mock | gguf | mlx | llama-server | ollama")
    ] = "mock",
    model_path: Annotated[Path | None, typer.Option("--model-path")] = None,
    server_url: Annotated[str, typer.Option("--server-url")] = "http://127.0.0.1:8080",
    ollama_model: Annotated[
        str, typer.Option("--ollama-model")
    ] = "hf.co/galinilin/cellgemma-e4b-GGUF:Q6_K",
    ollama_host: Annotated[str, typer.Option("--ollama-host")] = "http://127.0.0.1:11434",
    decoder_dir: Annotated[Path | None, typer.Option("--decoder-dir")] = None,
    temperature: Annotated[float, typer.Option("--temperature", "-t")] = 0.7,
    max_new_tokens: Annotated[int, typer.Option("--max-new-tokens", "-m")] = 384,
    n_ctx: Annotated[int, typer.Option("--n-ctx")] = 8192,
    seed: Annotated[int, typer.Option("--seed")] = 0,
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
) -> None:
    """Run the 4-axis falsification & calibration audit on a perturbation prediction."""
    if h5ad_path is not None:
        if not group:
            console.print("[red]Provide --group <cell_type> when using --h5ad.[/red]")
            raise typer.Exit(code=2)
        cell = load_cell_profile_from_h5ad(
            h5ad_path=h5ad_path,
            cell_type_value=group,
            cell_type_col=cell_type_col,
            role="target",
        )
    else:
        cell = _resolve_cell(cell_file, preset)

    runner = _resolve_backend(
        backend=backend,
        model_path=model_path,
        n_ctx=n_ctx,
        server_url=server_url,
        ollama_model=ollama_model,
        ollama_host=ollama_host,
    )
    decoder = _resolve_decoder(decoder_dir)
    regulons = load_regulons(regulons_file) if regulons_file is not None else None
    spec = PerturbationSpec(
        items=[
            PerturbationItem(
                kind=kind,
                name=drug,
                smiles=smiles if kind == PerturbationKind.SMALL_MOLECULE else None,
                concentration=concentration,
                kg_sentence=kg_sentence,
            )
        ]
    )

    auditor = CalibrationAuditor(
        workspace_dir=workspace,
        backend=runner,
        decoder=decoder,
        regulons=regulons,
    )
    report = auditor.audit(
        cell=cell,
        perturbation=spec,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        seed=seed,
        dropout_rate=dropout_rate,
        n_dropout_probes=dropout_probes,
        jitter_sigma=jitter_sigma,
    )

    verdict_color = {
        "HIGH_CONFIDENCE": "green",
        "MODERATE_VERIFY": "yellow",
        "LOW_CONFIDENCE_FLAGGED": "red",
    }[report.verdict]

    console.print(
        Panel(
            f"[bold]Backend:[/bold] {report.backend_model} | "
            f"[bold]Cell:[/bold] {report.cell_type}\n"
            f"[bold]Perturbation:[/bold] {report.perturbation.label}\n"
            f"[bold]Verdict:[/bold] [{verdict_color}]{report.verdict}[/{verdict_color}] | "
            f"[bold]Composite Score:[/bold] {report.composite_calibration_score * 100:.1f}% | "
            f"[bold]daftar:[/bold] {report.daftar_run_id}",
            title=f"derman Falsification & Calibration Audit: {report.audit_id}",
        )
    )

    tbl = Table(title="4-Axis Falsification & Calibration Scorecard")
    tbl.add_column("Axis", style="bold cyan")
    tbl.add_column("Score", justify="right")
    tbl.add_column("Diagnostics")
    tbl.add_row(
        "1. Mean-Shift & Vehicle Contrast",
        f"{report.mean_shift_gain.score * 100:.1f}%",
        f"Residual L2={report.mean_shift_gain.baseline_residual_l2:.3f}, "
        f"DMSO Overlap={report.mean_shift_gain.vehicle_overlap_jaccard * 100:.1f}%",
    )
    sa = report.shortcut_ablation
    tbl.add_row(
        "2. SMILES vs. Name Shortcut",
        f"{sa.score * 100:.1f}%",
        f"Risk={sa.risk_level}, "
        f"SMILES-only={f'{sa.smiles_only_retention * 100:.1f}%' if sa.smiles_only_retention is not None else 'N/A'}, "
        f"Name-only={f'{sa.name_only_retention * 100:.1f}%' if sa.name_only_retention is not None else 'N/A'}",
    )
    ds = report.dropout_sensitivity
    tbl.add_row(
        "3. Dropout & Rank-Jitter",
        f"{ds.score * 100:.1f}%",
        f"Dropout({int(ds.dropout_rate * 100)}%)={ds.dropout_stability * 100:.1f}%, "
        f"Rank-Jitter={ds.rank_jitter_stability * 100:.1f}%",
    )
    rc = report.regulon_consistency
    tbl.add_row(
        "4. TF-Regulon Consistency",
        f"{rc.score * 100:.1f}%",
        f"Concordant Edges={rc.n_concordant_edges}/{rc.n_evaluated_edges}, "
        f"Active Modules={rc.n_evaluated_modules}",
    )
    console.print(tbl)

    if report.warnings:
        console.print("\n[bold yellow]Falsification Warnings:[/bold yellow]")
        for w in report.warnings:
            console.print(f"  [yellow]- {w}[/yellow]")
            
            
def _resolve_candidate_by_name(
    name_or_id: str,
    library: list[CompoundCandidate],
) -> CompoundCandidate:
    needle = name_or_id.strip().lower()
    for cand in library:
        if cand.candidate_id.lower() == needle:
            return cand
        if any(it.name.lower() == needle for it in cand.perturbation.items):
            return cand
    return CompoundCandidate(
        candidate_id=needle.replace(" ", "_"),
        mechanism_class="custom",
        perturbation=PerturbationSpec(
            items=[
                PerturbationItem(
                    kind=PerturbationKind.SMALL_MOLECULE,
                    name=name_or_id.strip(),
                )
            ]
        ),
    )


def _render_sequence_report(report: SequentialPlanReport, top_n: int = 12) -> None:
    console.print(
        Panel(
            f"[bold]Target:[/bold] {report.target_cell_type} | "
            f"[bold]Bystander:[/bold] {report.bystander_cell_type}\n"
            f"[bold]Backend:[/bold] {report.backend_model} | "
            f"[bold]Primers (beam={report.beam_width}):[/bold] {', '.join(report.selected_primer_ids)}\n"
            f"[bold]Pareto Regimens:[/bold] {', '.join(report.pareto_regimen_ids)} | "
            f"[bold]daftar:[/bold] {report.daftar_run_id}",
            title=f"derman Closed-Loop 2-Step Sensitization Plan: {report.plan_id}",
        )
    )

    tbl = Table(title="Closed-Loop 2-Step Regimen Ranking (s0 -> s1 -> s2)")
    tbl.add_column("Rank", justify="right")
    tbl.add_column("Sequence (A -> B)", style="bold cyan")
    tbl.add_column("Cum. Eff.", justify="right", style="green")
    tbl.add_column("Synergy", justify="right")
    tbl.add_column("Byst. Shift", justify="right", style="red")
    tbl.add_column("Cum. TWI", justify="right", style="bold yellow")
    tbl.add_column("Order Asym.", justify="right")
    tbl.add_column("Escapes", justify="right")
    tbl.add_column("Drift", justify="center")
    tbl.add_column("Pareto", justify="center")

    for idx, r in enumerate(report.results[:top_n], start=1):
        asym = f"{r.order_asymmetry_twi:+.3f}" if r.order_asymmetry_twi is not None else "—"
        drift_color = {"LOW": "green", "MODERATE": "yellow", "HIGH": "red"}[
            r.drift.extrapolation_risk
        ]
        tbl.add_row(
            str(idx),
            f"{r.primer_label} -> {r.followup_label}",
            f"{r.cumulative_target_efficacy:+.3f}",
            f"{r.priming_synergy_gain:+.3f}",
            f"{r.cumulative_bystander_toxicity:.3f}",
            f"{r.cumulative_twi:+.3f}",
            asym,
            str(r.n_unresolved_escapes),
            f"[{drift_color}]{r.drift.extrapolation_risk}[/{drift_color}]",
            "[bold green]*[/bold green]" if r.is_pareto_optimal else "",
        )
    console.print(tbl)

    escapes = [(r, h) for r in report.results[:top_n] for h in r.escape_hits]
    if escapes:
        console.print("\n[bold yellow]Compensatory Escape Pathways Detected:[/bold yellow]")
        for r, h in escapes[:10]:
            console.print(
                f"  - [cyan]{r.primer_label} -> {r.followup_label}[/cyan]: "
                f"[bold]{h.gene}[/bold] ({h.pathway}) "
                f"step1={h.lfc_after_step1:+.2f}, cum={h.lfc_after_step2:+.2f} "
                f"[{h.status}]"
            )


@app.command()
def sequence(
    primer: Annotated[str, typer.Option("--primer", help="Step-1 primer drug name or ID")] = "Trametinib",
    followup: Annotated[str, typer.Option("--followup", help="Step-2 follow-up drug/cytokine name or ID")] = "IFNG",
    compare_reverse: Annotated[
        bool, typer.Option("--compare-reverse/--no-compare-reverse")
    ] = True,
    h5ad_path: Annotated[Path | None, typer.Option("--h5ad")] = None,
    cell_type_col: Annotated[str, typer.Option("--cell-type-col")] = "cell_type",
    target_group: Annotated[str | None, typer.Option("--target-group")] = None,
    bystander_group: Annotated[str | None, typer.Option("--bystander-group")] = None,
    target_preset: Annotated[str, typer.Option("--target-preset")] = "thyroid_tumor_low_gpnmb",
    bystander_preset: Annotated[
        str, typer.Option("--bystander-preset")
    ] = "healthy_bystander_epithelium",
    library_file: Annotated[Path | None, typer.Option("--library")] = None,
    target_up: Annotated[str, typer.Option("--target-up")] = "GPNMB,HLA-A,B2M",
    target_down: Annotated[str, typer.Option("--target-down")] = "MYC,MKI67",
    bystander_avoid_up: Annotated[
        str, typer.Option("--bystander-avoid-up")
    ] = "GPNMB,DDIT3,ATF4,HMOX1",
    bystander_avoid_down: Annotated[
        str, typer.Option("--bystander-avoid-down")
    ] = "MYH7,TNNT2,BCL2",
    penalty_weight: Annotated[float, typer.Option("--penalty-weight")] = 1.0,
    backend: Annotated[
        str, typer.Option("--backend", help="mock | gguf | mlx | llama-server | ollama")
    ] = "mock",
    model_path: Annotated[Path | None, typer.Option("--model-path")] = None,
    server_url: Annotated[str, typer.Option("--server-url")] = "http://127.0.0.1:8080",
    ollama_model: Annotated[
        str, typer.Option("--ollama-model")
    ] = "hf.co/galinilin/cellgemma-e4b-GGUF:Q6_K",
    ollama_host: Annotated[str, typer.Option("--ollama-host")] = "http://127.0.0.1:11434",
    decoder_dir: Annotated[Path | None, typer.Option("--decoder-dir")] = None,
    temperature: Annotated[float, typer.Option("--temperature", "-t")] = 0.7,
    max_new_tokens: Annotated[int, typer.Option("--max-new-tokens", "-m")] = 384,
    n_ctx: Annotated[int, typer.Option("--n-ctx")] = 8192,
    seed: Annotated[int, typer.Option("--seed")] = 0,
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
) -> None:
    """Simulate a closed-loop 2-step sequence (A -> B) and optional reverse (B -> A) order check."""
    if h5ad_path is not None:
        if not target_group or not bystander_group:
            console.print("[red]Provide both --target-group and --bystander-group with --h5ad.[/red]")
            raise typer.Exit(code=2)
        target_cell = load_cell_profile_from_h5ad(
            h5ad_path=h5ad_path, cell_type_value=target_group, cell_type_col=cell_type_col, role="target"
        )
        bystander_cell = load_cell_profile_from_h5ad(
            h5ad_path=h5ad_path, cell_type_value=bystander_group, cell_type_col=cell_type_col, role="bystander"
        )
    else:
        target_cell = _resolve_cell(None, target_preset)
        bystander_cell = _resolve_cell(None, bystander_preset)

    lib = load_compound_library(library_file) if library_file is not None else build_demo_compound_library()
    primer_cand = _resolve_candidate_by_name(primer, lib)
    followup_cand = _resolve_candidate_by_name(followup, lib)

    objective = TherapeuticObjective(
        target_up_genes=_parse_gene_csv(target_up),
        target_down_genes=_parse_gene_csv(target_down),
        bystander_avoid_up_genes=_parse_gene_csv(bystander_avoid_up),
        bystander_avoid_down_genes=_parse_gene_csv(bystander_avoid_down),
        bystander_penalty_weight=penalty_weight,
    )
    runner = _resolve_backend(
        backend=backend,
        model_path=model_path,
        n_ctx=n_ctx,
        server_url=server_url,
        ollama_model=ollama_model,
        ollama_host=ollama_host,
    )
    sequencer = ClosedLoopSequencer(
        workspace_dir=workspace, backend=runner, decoder=_resolve_decoder(decoder_dir)
    )
    report = sequencer.simulate_pair(
        primer=primer_cand,
        followup=followup_cand,
        target_cell=target_cell,
        bystander_cell=bystander_cell,
        objective=objective,
        compare_reverse=compare_reverse,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        seed=seed,
    )
    _render_sequence_report(report)


@app.command()
def plan_sequence(
    h5ad_path: Annotated[Path | None, typer.Option("--h5ad")] = None,
    cell_type_col: Annotated[str, typer.Option("--cell-type-col")] = "cell_type",
    target_group: Annotated[str | None, typer.Option("--target-group")] = None,
    bystander_group: Annotated[str | None, typer.Option("--bystander-group")] = None,
    target_preset: Annotated[str, typer.Option("--target-preset")] = "thyroid_tumor_low_gpnmb",
    bystander_preset: Annotated[
        str, typer.Option("--bystander-preset")
    ] = "healthy_bystander_epithelium",
    library_file: Annotated[Path | None, typer.Option("--library")] = None,
    beam_width: Annotated[int, typer.Option("--beam-width", "-b")] = 3,
    allow_repeat: Annotated[bool, typer.Option("--allow-repeat/--no-repeat")] = True,
    target_up: Annotated[str, typer.Option("--target-up")] = "GPNMB,HLA-A,B2M",
    target_down: Annotated[str, typer.Option("--target-down")] = "MYC,MKI67",
    bystander_avoid_up: Annotated[
        str, typer.Option("--bystander-avoid-up")
    ] = "GPNMB,DDIT3,ATF4,HMOX1",
    bystander_avoid_down: Annotated[
        str, typer.Option("--bystander-avoid-down")
    ] = "MYH7,TNNT2,BCL2",
    penalty_weight: Annotated[float, typer.Option("--penalty-weight")] = 1.0,
    backend: Annotated[
        str, typer.Option("--backend", help="mock | gguf | mlx | llama-server | ollama")
    ] = "mock",
    model_path: Annotated[Path | None, typer.Option("--model-path")] = None,
    server_url: Annotated[str, typer.Option("--server-url")] = "http://127.0.0.1:8080",
    ollama_model: Annotated[
        str, typer.Option("--ollama-model")
    ] = "hf.co/galinilin/cellgemma-e4b-GGUF:Q6_K",
    ollama_host: Annotated[str, typer.Option("--ollama-host")] = "http://127.0.0.1:11434",
    decoder_dir: Annotated[Path | None, typer.Option("--decoder-dir")] = None,
    temperature: Annotated[float, typer.Option("--temperature", "-t")] = 0.7,
    max_new_tokens: Annotated[int, typer.Option("--max-new-tokens", "-m")] = 384,
    n_ctx: Annotated[int, typer.Option("--n-ctx")] = 8192,
    seed: Annotated[int, typer.Option("--seed")] = 0,
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
) -> None:
    """Run closed-loop 2-step beam search over a compound library to discover sensitization regimens."""
    if h5ad_path is not None:
        if not target_group or not bystander_group:
            console.print("[red]Provide both --target-group and --bystander-group with --h5ad.[/red]")
            raise typer.Exit(code=2)
        target_cell = load_cell_profile_from_h5ad(
            h5ad_path=h5ad_path, cell_type_value=target_group, cell_type_col=cell_type_col, role="target"
        )
        bystander_cell = load_cell_profile_from_h5ad(
            h5ad_path=h5ad_path, cell_type_value=bystander_group, cell_type_col=cell_type_col, role="bystander"
        )
    else:
        target_cell = _resolve_cell(None, target_preset)
        bystander_cell = _resolve_cell(None, bystander_preset)

    candidates = load_compound_library(library_file) if library_file is not None else None
    objective = TherapeuticObjective(
        target_up_genes=_parse_gene_csv(target_up),
        target_down_genes=_parse_gene_csv(target_down),
        bystander_avoid_up_genes=_parse_gene_csv(bystander_avoid_up),
        bystander_avoid_down_genes=_parse_gene_csv(bystander_avoid_down),
        bystander_penalty_weight=penalty_weight,
    )
    runner = _resolve_backend(
        backend=backend,
        model_path=model_path,
        n_ctx=n_ctx,
        server_url=server_url,
        ollama_model=ollama_model,
        ollama_host=ollama_host,
    )
    sequencer = ClosedLoopSequencer(
        workspace_dir=workspace, backend=runner, decoder=_resolve_decoder(decoder_dir)
    )
    report = sequencer.plan(
        target_cell=target_cell,
        bystander_cell=bystander_cell,
        candidates=candidates,
        objective=objective,
        beam_width=beam_width,
        allow_repeat=allow_repeat,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        seed=seed,
    )
    _render_sequence_report(report)
    

@app.command()
def ask(
    query: Annotated[str, typer.Argument(help="Natural-language biology/drug-discovery request")],
    use_ollama_router: Annotated[
        bool, typer.Option("--use-ollama-router/--offline-router")
    ] = False,
    router_model: Annotated[
        str, typer.Option("--router-model", help="Local Ollama tool-calling router model")
    ] = "functiongemma",
    backend: Annotated[
        str, typer.Option("--backend", help="mock | gguf | mlx | llama-server | ollama")
    ] = "mock",
    model_path: Annotated[Path | None, typer.Option("--model-path")] = None,
    server_url: Annotated[str, typer.Option("--server-url")] = "http://127.0.0.1:8080",
    ollama_model: Annotated[
        str, typer.Option("--ollama-model")
    ] = "hf.co/galinilin/cellgemma-e4b-GGUF:Q6_K",
    ollama_host: Annotated[str, typer.Option("--ollama-host")] = "http://127.0.0.1:11434",
    decoder_dir: Annotated[Path | None, typer.Option("--decoder-dir")] = None,
    temperature: Annotated[float, typer.Option("--temperature", "-t")] = 0.7,
    max_new_tokens: Annotated[int, typer.Option("--max-new-tokens", "-m")] = 384,
    n_ctx: Annotated[int, typer.Option("--n-ctx")] = 8192,
    seed: Annotated[int, typer.Option("--seed")] = 0,
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
) -> None:
    """Route a natural-language lab query into a strict CellGemma workflow via FunctionGemma/offline router."""
    runner = _resolve_backend(
        backend=backend,
        model_path=model_path,
        n_ctx=n_ctx,
        server_url=server_url,
        ollama_model=ollama_model,
        ollama_host=ollama_host,
    )
    router = LabRouter(
        use_ollama=use_ollama_router,
        ollama_model=router_model,
        ollama_host=ollama_host,
    )
    resp = router.route_and_execute(
        query=query,
        workspace_dir=workspace,
        backend=runner,
        decoder=_resolve_decoder(decoder_dir),
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        seed=seed,
    )
    fb = f"\n[yellow]Fallback:[/yellow] {resp.decision.fallback_reason}" if resp.decision.fallback_reason else ""
    console.print(
        Panel(
            f"[bold]Router:[/bold] {resp.decision.router_backend} -> [cyan]{resp.decision.intent}[/cyan]\n"
            f"[bold]Args:[/bold] {resp.decision.arguments}\n"
            f"[bold]Summary:[/bold] {resp.summary}\n"
            f"[bold]Artifact:[/bold] {resp.artifact_type}/{resp.artifact_id} | "
            f"[bold]daftar:[/bold] {resp.daftar_run_id}{fb}",
            title="derman Lab Router Execution",
        )
    )


@app.command()
def serve(
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", "-p")] = 8765,
    backend: Annotated[
        str, typer.Option("--backend", help="mock | gguf | mlx | llama-server | ollama")
    ] = "mock",
    model_path: Annotated[Path | None, typer.Option("--model-path")] = None,
    server_url: Annotated[str, typer.Option("--server-url")] = "http://127.0.0.1:8080",
    ollama_model: Annotated[
        str, typer.Option("--ollama-model")
    ] = "hf.co/galinilin/cellgemma-e4b-GGUF:Q6_K",
    ollama_host: Annotated[str, typer.Option("--ollama-host")] = "http://127.0.0.1:11434",
    decoder_dir: Annotated[Path | None, typer.Option("--decoder-dir")] = None,
    n_ctx: Annotated[int, typer.Option("--n-ctx")] = 8192,
    use_ollama_router: Annotated[
        bool, typer.Option("--use-ollama-router/--offline-router")
    ] = False,
    router_model: Annotated[str, typer.Option("--router-model")] = "functiongemma",
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
) -> None:
    """Launch the zero-CDN localhost FastAPI workstation UI."""
    try:
        import uvicorn

        from derman.server import create_app
    except ImportError as exc:
        console.print(
            "[red]FastAPI/uvicorn not installed.[/red] Run: [cyan]uv sync --extra api[/cyan]"
        )
        raise typer.Exit(code=2) from exc

    runner = _resolve_backend(
        backend=backend,
        model_path=model_path,
        n_ctx=n_ctx,
        server_url=server_url,
        ollama_model=ollama_model,
        ollama_host=ollama_host,
    )
    fastapi_app = create_app(
        workspace_dir=workspace,
        backend=runner,
        decoder=_resolve_decoder(decoder_dir),
        use_ollama_router=use_ollama_router,
        router_model=router_model,
        ollama_host=ollama_host,
    )
    console.print(
        f"[bold green]derman workstation listening at[/bold green] "
        f"[cyan]http://{host}:{port}[/cyan] (backend={runner.model_id})"
    )
    uvicorn.run(fastapi_app, host=host, port=port)