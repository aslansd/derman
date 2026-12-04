from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from derman import __version__
from derman.anndata_io import (
    build_demo_compound_library,
    inspect_h5ad_groups,
    load_cell_profile_from_h5ad,
)
from derman.auditor import CalibrationAuditor
from derman.backend import CellGemmaBackend, DeterministicMockCellGemma
from derman.decoder import ExpressionDecoder
from derman.engine import PerturbationEngine
from derman.preprocessing import build_demo_profiles
from derman.router import LabRouter
from derman.schema import (
    CellProfile,
    CompoundCandidate,
    PerturbationItem,
    PerturbationKind,
    PerturbationSpec,
    TherapeuticObjective,
    WorkspaceArtifactItem,
)
from derman.screener import TherapeuticWindowScreener
from derman.sequencer import ClosedLoopSequencer

STATIC_DIR = Path(__file__).resolve().parent / "static"
_ARTIFACT_KINDS = ("predictions", "screens", "audits", "sequences")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


class PredictRequest(BaseModel):
    drug: str = "Trametinib"
    kind: PerturbationKind = PerturbationKind.SMALL_MOLECULE
    smiles: str | None = (
        "CC1=C2C(=C(N(C1=O)C)NC3=C(C=C(C=C3)I)F)C(=O)N(C(=O)N2C4=CC(=CC=C4)NC(=O)C)C5CC5"
    )
    concentration: str | None = "0.5 uM"
    kg_sentence: str | None = None
    preset: str = "thyroid_tumor_low_gpnmb"
    h5ad_path: str | None = None
    cell_type_col: str = "cell_type"
    group: str | None = None
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_new_tokens: int = Field(default=384, ge=16, le=8192)
    seed: int = 0


class ScreenRequest(BaseModel):
    target_preset: str = "thyroid_tumor_low_gpnmb"
    bystander_preset: str = "healthy_bystander_epithelium"
    h5ad_path: str | None = None
    cell_type_col: str = "cell_type"
    target_group: str | None = None
    bystander_group: str | None = None
    target_up: list[str] = Field(default_factory=lambda: ["GPNMB", "HLA-A", "B2M"])
    target_down: list[str] = Field(default_factory=lambda: ["MYC", "MKI67"])
    bystander_avoid_up: list[str] = Field(
        default_factory=lambda: ["GPNMB", "DDIT3", "ATF4", "HMOX1"]
    )
    bystander_avoid_down: list[str] = Field(
        default_factory=lambda: ["MYH7", "TNNT2", "BCL2"]
    )
    penalty_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    replicates: int = Field(default=3, ge=1, le=10)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_new_tokens: int = Field(default=384, ge=16, le=8192)
    seed: int = 0


class AuditRequest(BaseModel):
    drug: str = "Trametinib"
    kind: PerturbationKind = PerturbationKind.SMALL_MOLECULE
    smiles: str | None = (
        "CC1=C2C(=C(N(C1=O)C)NC3=C(C=C(C=C3)I)F)C(=O)N(C(=O)N2C4=CC(=CC=C4)NC(=O)C)C5CC5"
    )
    concentration: str | None = "0.5 uM"
    preset: str = "thyroid_tumor_low_gpnmb"
    dropout_rate: float = Field(default=0.15, ge=0.05, le=0.5)
    dropout_probes: int = Field(default=2, ge=1, le=5)
    jitter_sigma: float = Field(default=0.05, ge=0.01, le=0.5)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_new_tokens: int = Field(default=384, ge=16, le=8192)
    seed: int = 0


class SequenceRequest(BaseModel):
    mode: Literal["pair", "beam"] = "pair"
    primer: str = "Trametinib"
    followup: str = "IFNG"
    compare_reverse: bool = True
    beam_width: int = Field(default=3, ge=1, le=6)
    allow_repeat: bool = True
    target_preset: str = "thyroid_tumor_low_gpnmb"
    bystander_preset: str = "healthy_bystander_epithelium"
    target_up: list[str] = Field(default_factory=lambda: ["GPNMB", "HLA-A", "B2M"])
    target_down: list[str] = Field(default_factory=lambda: ["MYC", "MKI67"])
    bystander_avoid_up: list[str] = Field(
        default_factory=lambda: ["GPNMB", "DDIT3", "ATF4", "HMOX1"]
    )
    bystander_avoid_down: list[str] = Field(
        default_factory=lambda: ["MYH7", "TNNT2", "BCL2"]
    )
    penalty_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_new_tokens: int = Field(default=384, ge=16, le=8192)
    seed: int = 0


class AskRequest(BaseModel):
    query: str = Field(..., min_length=2)
    use_ollama_router: bool | None = None
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_new_tokens: int = Field(default=384, ge=16, le=8192)
    seed: int = 0


class InspectH5adRequest(BaseModel):
    h5ad_path: str
    cell_type_col: str = "cell_type"


def _list_workspace_artifacts(workspace_dir: Path) -> list[WorkspaceArtifactItem]:
    items: list[WorkspaceArtifactItem] = []
    for kind in _ARTIFACT_KINDS:
        folder = workspace_dir / kind
        if not folder.exists():
            continue
        for path in sorted(folder.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:25]:
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            label = ""
            if kind == "predictions":
                pert = raw.get("perturbation", {})
                its = pert.get("items", [])
                label = f"{its[0].get('name', 'drug') if its else 'drug'} -> {raw.get('cell_type', '')}"
            elif kind == "screens":
                label = f"{raw.get('n_candidates', 0)} compounds ({raw.get('target_cell_type', '')})"
            elif kind == "audits":
                label = f"{raw.get('verdict', '')} ({round(float(raw.get('composite_calibration_score', 0.0)) * 100, 1)}%)"
            elif kind == "sequences":
                label = f"{raw.get('n_regimens_evaluated', 0)} regimens (beam={raw.get('beam_width', 0)})"
            items.append(
                WorkspaceArtifactItem(
                    kind=kind,  # type: ignore[arg-type]
                    artifact_id=path.stem,
                    created_utc=str(raw.get("created_utc", "")),
                    label=label,
                    daftar_run_id=raw.get("daftar_run_id"),
                )
            )
    items.sort(key=lambda it: it.created_utc, reverse=True)
    return items[:40]


def _resolve_cell_from_req(
    preset: str,
    h5ad_path: str | None,
    cell_type_col: str,
    group: str | None,
    role: Literal["target", "bystander"],
) -> CellProfile:
    if h5ad_path:
        if not group:
            raise HTTPException(status_code=400, detail="Provide group name when specifying h5ad_path.")
        return load_cell_profile_from_h5ad(
            h5ad_path=Path(h5ad_path),
            cell_type_value=group,
            cell_type_col=cell_type_col,
            role=role,
        )
    demos = build_demo_profiles()
    if preset not in demos:
        raise HTTPException(status_code=400, detail=f"Unknown preset: {preset}")
    return demos[preset]


def _lookup_candidate(name: str, library: list[CompoundCandidate]) -> CompoundCandidate:
    needle = name.strip().lower()
    for cand in library:
        if cand.candidate_id.lower() == needle or any(
            it.name.lower() == needle for it in cand.perturbation.items
        ):
            return cand
    return CompoundCandidate(
        candidate_id=needle.replace(" ", "_"),
        mechanism_class="custom",
        perturbation=PerturbationSpec(
            items=[PerturbationItem(kind=PerturbationKind.SMALL_MOLECULE, name=name.strip())]
        ),
    )


def create_app(
    workspace_dir: Path = Path("./derman_workspace"),
    backend: CellGemmaBackend | None = None,
    decoder: ExpressionDecoder | None = None,
    use_ollama_router: bool = False,
    router_model: str = "functiongemma",
    ollama_host: str = "http://127.0.0.1:11434",
) -> FastAPI:
    """Create the zero-CDN localhost FastAPI workstation app for derman."""
    active_backend = backend if backend is not None else DeterministicMockCellGemma()
    active_decoder = decoder if decoder is not None else ExpressionDecoder.analytic()
    workspace_dir.mkdir(parents=True, exist_ok=True)

    app = FastAPI(
        title="derman — On-Device Virtual-Cell Workstation",
        version=__version__,
        description="Therapeutic-window screening, falsification auditing, and closed-loop sensitization for CellGemma.",
    )

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        if not html_path.exists():
            raise HTTPException(status_code=500, detail="Bundled UI index.html not found.")
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "backend_model": active_backend.model_id,
            "decoder": active_decoder.spec.model_dump(mode="json"),
            "workspace_dir": str(workspace_dir.resolve()),
            "router_default_ollama": use_ollama_router,
            "router_model": router_model,
        }

    @app.get("/api/catalog")
    def catalog() -> dict[str, Any]:
        demos = build_demo_profiles()
        library = build_demo_compound_library()
        return {
            "presets": [
                {
                    "key": key,
                    "cell_id": prof.cell_id,
                    "cell_type": prof.cell_type,
                    "tissue": prof.tissue,
                    "role": prof.role,
                    "n_genes": len(prof.expression),
                }
                for key, prof in demos.items()
            ],
            "library": [
                {
                    "candidate_id": c.candidate_id,
                    "name": c.perturbation.items[0].name,
                    "kind": c.perturbation.items[0].kind.value,
                    "smiles": c.perturbation.items[0].smiles,
                    "concentration": c.perturbation.items[0].concentration,
                    "mechanism_class": c.mechanism_class,
                    "label": c.perturbation.label,
                }
                for c in library
            ],
            "default_objective": TherapeuticObjective().model_dump(mode="json"),
            "artifacts": [a.model_dump(mode="json") for a in _list_workspace_artifacts(workspace_dir)],
        }

    @app.get("/api/artifacts/{kind}/{artifact_id}")
    def get_artifact(kind: str, artifact_id: str) -> dict[str, Any]:
        if kind not in _ARTIFACT_KINDS:
            raise HTTPException(status_code=400, detail=f"Invalid artifact kind: {kind}")
        if not _SAFE_ID_RE.match(artifact_id) or ".." in artifact_id:
            raise HTTPException(status_code=400, detail="Invalid artifact_id.")
        path = workspace_dir / kind / f"{artifact_id}.json"
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"Artifact {kind}/{artifact_id} not found.")
        return json.loads(path.read_text(encoding="utf-8"))

    @app.post("/api/h5ad/inspect")
    def inspect_h5ad(req: InspectH5adRequest) -> dict[str, Any]:
        p = Path(req.h5ad_path)
        if not p.exists():
            raise HTTPException(status_code=404, detail=f"File not found: {req.h5ad_path}")
        try:
            return inspect_h5ad_groups(h5ad_path=p, cell_type_col=req.cell_type_col)
        except ImportError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/predict")
    def run_predict(req: PredictRequest) -> dict[str, Any]:
        cell = _resolve_cell_from_req(
            preset=req.preset,
            h5ad_path=req.h5ad_path,
            cell_type_col=req.cell_type_col,
            group=req.group,
            role="target",
        )
        spec = PerturbationSpec(
            items=[
                PerturbationItem(
                    kind=req.kind,
                    name=req.drug,
                    smiles=req.smiles if req.kind == PerturbationKind.SMALL_MOLECULE else None,
                    concentration=req.concentration,
                    kg_sentence=req.kg_sentence,
                )
            ]
        )
        engine = PerturbationEngine(
            workspace_dir=workspace_dir, backend=active_backend, decoder=active_decoder
        )
        pred = engine.predict(
            cell=cell,
            perturbation=spec,
            temperature=req.temperature,
            max_new_tokens=req.max_new_tokens,
            seed=req.seed,
        )
        return pred.model_dump(mode="json")

    @app.post("/api/screen")
    def run_screen(req: ScreenRequest) -> dict[str, Any]:
        target_cell = _resolve_cell_from_req(
            preset=req.target_preset,
            h5ad_path=req.h5ad_path,
            cell_type_col=req.cell_type_col,
            group=req.target_group,
            role="target",
        )
        bystander_cell = _resolve_cell_from_req(
            preset=req.bystander_preset,
            h5ad_path=req.h5ad_path,
            cell_type_col=req.cell_type_col,
            group=req.bystander_group,
            role="bystander",
        )
        objective = TherapeuticObjective(
            target_up_genes=req.target_up,
            target_down_genes=req.target_down,
            bystander_avoid_up_genes=req.bystander_avoid_up,
            bystander_avoid_down_genes=req.bystander_avoid_down,
            bystander_penalty_weight=req.penalty_weight,
        )
        screener = TherapeuticWindowScreener(
            workspace_dir=workspace_dir, backend=active_backend, decoder=active_decoder
        )
        report = screener.screen(
            target_cell=target_cell,
            bystander_cell=bystander_cell,
            objective=objective,
            n_replicates=req.replicates,
            temperature=req.temperature,
            max_new_tokens=req.max_new_tokens,
            base_seed=req.seed,
        )
        return report.model_dump(mode="json")

    @app.post("/api/audit")
    def run_audit(req: AuditRequest) -> dict[str, Any]:
        cell = _resolve_cell_from_req(
            preset=req.preset,
            h5ad_path=None,
            cell_type_col="cell_type",
            group=None,
            role="target",
        )
        spec = PerturbationSpec(
            items=[
                PerturbationItem(
                    kind=req.kind,
                    name=req.drug,
                    smiles=req.smiles if req.kind == PerturbationKind.SMALL_MOLECULE else None,
                    concentration=req.concentration,
                )
            ]
        )
        auditor = CalibrationAuditor(
            workspace_dir=workspace_dir, backend=active_backend, decoder=active_decoder
        )
        report = auditor.audit(
            cell=cell,
            perturbation=spec,
            temperature=req.temperature,
            max_new_tokens=req.max_new_tokens,
            seed=req.seed,
            dropout_rate=req.dropout_rate,
            n_dropout_probes=req.dropout_probes,
            jitter_sigma=req.jitter_sigma,
        )
        return report.model_dump(mode="json")

    @app.post("/api/sequence")
    def run_sequence(req: SequenceRequest) -> dict[str, Any]:
        target_cell = _resolve_cell_from_req(
            preset=req.target_preset,
            h5ad_path=None,
            cell_type_col="cell_type",
            group=None,
            role="target",
        )
        bystander_cell = _resolve_cell_from_req(
            preset=req.bystander_preset,
            h5ad_path=None,
            cell_type_col="cell_type",
            group=None,
            role="bystander",
        )
        objective = TherapeuticObjective(
            target_up_genes=req.target_up,
            target_down_genes=req.target_down,
            bystander_avoid_up_genes=req.bystander_avoid_up,
            bystander_avoid_down_genes=req.bystander_avoid_down,
            bystander_penalty_weight=req.penalty_weight,
        )
        sequencer = ClosedLoopSequencer(
            workspace_dir=workspace_dir, backend=active_backend, decoder=active_decoder
        )
        if req.mode == "pair":
            lib = build_demo_compound_library()
            primer_cand = _lookup_candidate(req.primer, lib)
            followup_cand = _lookup_candidate(req.followup, lib)
            report = sequencer.simulate_pair(
                primer=primer_cand,
                followup=followup_cand,
                target_cell=target_cell,
                bystander_cell=bystander_cell,
                objective=objective,
                compare_reverse=req.compare_reverse,
                temperature=req.temperature,
                max_new_tokens=req.max_new_tokens,
                seed=req.seed,
            )
        else:
            report = sequencer.plan(
                target_cell=target_cell,
                bystander_cell=bystander_cell,
                objective=objective,
                beam_width=req.beam_width,
                allow_repeat=req.allow_repeat,
                temperature=req.temperature,
                max_new_tokens=req.max_new_tokens,
                seed=req.seed,
            )
        return report.model_dump(mode="json")

    @app.post("/api/ask")
    def ask_lab_router(req: AskRequest) -> dict[str, Any]:
        use_ollama = use_ollama_router if req.use_ollama_router is None else req.use_ollama_router
        router = LabRouter(
            use_ollama=use_ollama,
            ollama_model=router_model,
            ollama_host=ollama_host,
        )
        resp = router.route_and_execute(
            query=req.query,
            workspace_dir=workspace_dir,
            backend=active_backend,
            decoder=active_decoder,
            temperature=req.temperature,
            max_new_tokens=req.max_new_tokens,
            seed=req.seed,
        )
        return resp.model_dump(mode="json")

    return app