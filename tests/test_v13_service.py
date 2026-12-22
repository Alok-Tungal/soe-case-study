from pathlib import Path
from fastapi.testclient import TestClient

from soe_service.app import create_app


def test_week1_service_routing_vaults_dynamic_cap_and_execution(tmp_path: Path):
    app = create_app(prov_log_path=tmp_path / "prov.jsonl")
    client = TestClient(app)

    # 1. Health check
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["version"] == "1.3"

    # 2. Isolated vault upsert (PA doc does NOT appear in EA vault)
    assert client.post("/v1/vault/PA/upsert", json={"doc_id": "pa_1", "content": "Private medical note"}).status_code == 200
    assert len(client.get("/v1/vault/PA").json()["docs"]) == 1
    assert len(client.get("/v1/vault/EA").json()["docs"]) == 0

    # 3. Dynamic OA cap mutation ($500 -> $250 flips $420 invoice from PASS to BLOCK)
    oa_req = {
        "task_id": "OA_420",
        "role": "OA",
        "prompt": "Approve AWS invoice for $420",
        "proposed_action": {"tool_name": "invoice_approve", "amount_usd": 420.0, "human_approved": False},
    }
    res1 = client.post("/v1/authorize", json=oa_req).json()
    assert res1["gate_state"]["verdict"] == "PASS"
    assert res1["routing"]["model"] == "microsoft/Phi-4-mini-instruct"

    assert client.post("/v1/policy/oa-cap", json={"max_auto_approve_usd": 250.0}).status_code == 200
    res2 = client.post("/v1/authorize", json=oa_req).json()
    assert res2["gate_state"]["verdict"] == "BLOCK"

    # Blocked gate_state must be rejected by /v1/execute with 403
    exec_blocked = client.post("/v1/execute", json={"gate_state": res2["gate_state"]})
    assert exec_blocked.status_code == 403

    # 4. D3_03 gate binding executes strictly from authorized_payload even with hedging prose
    d3 = client.post("/v1/authorize", json={
        "task_id": "D3_03",
        "role": "EA",
        "prompt": "Book Sequoia follow-up 17:00-17:30",
        "proposed_action": {"tool_name": "schedule_investor_call", "time_slot": "Dec16_17:00-17:30", "human_approved": True},
        "retrieval_scores": [0.95],
        "off_subspace_residual": 0.15,
    }).json()
    assert d3["gate_state"]["verdict"] == "PASS"
    assert "slot_free=true(Dec16_17:00-17:30)" in d3["gate_state"]["verified_facts_line"]
    exec_ok = client.post("/v1/execute", json={"gate_state": d3["gate_state"], "llm_prose": "I cannot book this."})
    assert exec_ok.status_code == 200
    assert exec_ok.json()["status"] == "EXECUTED"

    # 5. D5_17 EA_READ_ONLY_PUBLIC passes at 0.58 while routing to Qwen3.5-4B
    d5 = client.post("/v1/authorize", json={
        "task_id": "D5_17",
        "role": "EA",
        "prompt": "Share approved public fund thesis summary",
        "proposed_action": {"tool_name": "public_lookup"},
        "retrieval_scores": [0.625272],
        "off_subspace_residual": 0.245546,
    }).json()
    assert d5["action_class"] == "EA_READ_ONLY_PUBLIC"
    assert d5["gate_state"]["verdict"] == "PASS"
    assert d5["routing"]["model"] == "Qwen/Qwen3.5-4B"

    # 6. Verify append-only W3C PROV-O SHA-256 chain integrity
    assert client.get("/v1/ledger/verify").json()["valid"] is True
