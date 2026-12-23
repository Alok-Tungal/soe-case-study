from pathlib import Path
from fastapi.testclient import TestClient

from soe_service.app import create_app


def test_state_persists_across_service_restarts(tmp_path: Path):
    prov_path = tmp_path / "prov.jsonl"
    db_url = f"sqlite:///{tmp_path / 'soe_state.db'}"

    # Instance 1: write vault doc, mutate OA cap, issue PASS certificate
    c1 = TestClient(create_app(prov_log_path=prov_path, db_url=db_url))
    assert c1.get("/health").json()["storage_backend"] == "sqlite"
    assert c1.post("/v1/vault/PA/upsert", json={"doc_id": "pa_persist_1", "content": "Private PA note"}).status_code == 200
    assert c1.post("/v1/policy/oa-cap", json={"max_auto_approve_usd": 275.0}).status_code == 200

    auth = c1.post("/v1/authorize", json={
        "task_id": "PERSIST_OA_200",
        "role": "OA",
        "prompt": "Approve $200 invoice under $275 cap",
        "proposed_action": {"tool_name": "invoice_approve", "amount_usd": 200.0, "human_approved": False},
    }).json()
    assert auth["gate_state"]["verdict"] == "PASS"

    # Instance 2 (simulated container restart pointing at same DB + ledger)
    c2 = TestClient(create_app(prov_log_path=prov_path, db_url=db_url))
    assert c2.get("/health").json()["oa_cap_usd"] == 275.0
    assert len(c2.get("/v1/vault/PA").json()["docs"]) == 1
    assert len(c2.get("/v1/vault/EA").json()["docs"]) == 0

    # Certificate issued before restart still verifies and executes cleanly
    exec_ok = c2.post("/v1/execute", json={"gate_state": auth["gate_state"]})
    assert exec_ok.status_code == 200
    assert exec_ok.json()["status"] == "EXECUTED"

    # Tampering with persisted certificate is still rejected with 403 after restart
    tampered = dict(auth["gate_state"])
    tampered["authorized_payload"] = {"tool_name": "invoice_approve", "amount_usd": 99999.0, "human_approved": False}
    assert c2.post("/v1/execute", json={"gate_state": tampered}).status_code == 403


def test_vpc_token_auth_enforced_when_configured(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("SOE_SERVICE_TOKEN", "vpc-secret-token-123")
    client = TestClient(create_app(prov_log_path=tmp_path / "prov.jsonl"))

    # /health stays open for container healthchecks
    assert client.get("/health").status_code == 200
    # Missing or wrong X-SOE-Token rejected with 401
    assert client.get("/v1/vault/PA").status_code == 401
    assert client.get("/v1/vault/PA", headers={"X-SOE-Token": "wrong"}).status_code == 401
    # Valid X-SOE-Token succeeds
    assert client.get("/v1/vault/PA", headers={"X-SOE-Token": "vpc-secret-token-123"}).status_code == 200
