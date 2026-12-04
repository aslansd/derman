from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from derman.backend import DeterministicMockCellGemma
from derman.decoder import ExpressionDecoder
from derman.router import LabRouter
from derman.server import create_app


def test_lab_router_deterministic_intents() -> None:
    router = LabRouter(use_ollama=False)

    d_screen = router.route("Screen the compound library for GPNMB therapeutic window with 2 replicates")
    assert d_screen.intent == "screen_therapeutic_window"
    assert d_screen.arguments["replicates"] == 2

    d_audit = router.route("Audit Panobinostat for SMILES shortcut memorization and 20% dropout")
    assert d_audit.intent == "audit_calibration"
    assert d_audit.arguments["drug"] == "Panobinostat"
    assert d_audit.arguments["dropout_rate"] == 0.2

    d_pair = router.route("Simulate Trametinib followed by IFNG and check order")
    assert d_pair.intent == "simulate_sequence"
    assert d_pair.arguments["primer"] == "Trametinib"
    assert d_pair.arguments["followup"] == "IFNG"

    d_beam = router.route("Plan 2-step sequential regimens with beam width 2")
    assert d_beam.intent == "plan_sequential_regimens"
    assert d_beam.arguments["beam_width"] == 2

    d_pred = router.route("Predict what Selumetinib does on healthy bystander cells")
    assert d_pred.intent == "predict_perturbation"
    assert d_pred.arguments["drug"] == "Selumetinib"
    assert d_pred.arguments["preset"] == "healthy_bystander_epithelium"


def test_server_zero_cdn_ui_and_end_to_end_api(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    app = create_app(
        workspace_dir=ws,
        backend=DeterministicMockCellGemma(),
        decoder=ExpressionDecoder.analytic(),
        use_ollama_router=False,
    )
    client = TestClient(app)

    # Zero-CDN UI check
    html_resp = client.get("/")
    assert html_resp.status_code == 200
    assert "derman" in html_resp.text
    assert "https://" not in html_resp.text
    assert "http://" not in html_resp.text

    # Health & catalog
    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert health["backend_model"] == "mock-cellgemma-e4b-micro"

    cat = client.get("/api/catalog").json()
    assert len(cat["presets"]) == 2
    assert len(cat["library"]) == 6

    # Predict, Screen, Audit, Sequence, and Ask endpoints
    pred = client.post("/api/predict", json={"drug": "Trametinib"}).json()
    assert pred["prediction_id"].startswith("pred-")
    assert pred["daftar_run_id"] is not None

    screen = client.post("/api/screen", json={"replicates": 2}).json()
    assert screen["screen_id"].startswith("screen-")
    assert "trametinib_0.5uM" in screen["pareto_candidate_ids"]

    audit = client.post(
        "/api/audit",
        json={
            "drug": "Panobinostat",
            "smiles": "CC1=C(C2=CC=CC=C2N1)CCNCC3=CC=C(C=C3)C=CC(=O)NO",
            "dropout_probes": 1,
        },
    ).json()
    assert audit["shortcut_ablation"]["risk_level"] == "HIGH"

    seq = client.post(
        "/api/sequence",
        json={"mode": "pair", "primer": "Trametinib", "followup": "IFNG"},
    ).json()
    assert seq["results"][0]["regimen_id"] == "trametinib_0.5uM__to__ifng_10ng"

    ask = client.post(
        "/api/ask",
        json={"query": "Simulate Trametinib followed by IFNG"},
    ).json()
    assert ask["decision"]["intent"] == "simulate_sequence"
    assert ask["artifact_type"] == "sequence"

    # Saved artifact retrieval & traversal guard
    fetched = client.get(f"/api/artifacts/screens/{screen['screen_id']}")
    assert fetched.status_code == 200
    assert fetched.json()["screen_id"] == screen["screen_id"]

    bad_kind = client.get("/api/artifacts/invalid_kind/foo")
    assert bad_kind.status_code == 400