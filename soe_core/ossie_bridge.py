from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from rdflib import Graph, Namespace

from soe_core.policy_gate import SHACLPolicyGate

SH = Namespace("http://www.w3.org/ns/shacl#")


def build_i2u_ossie_semantic_model() -> Dict[str, Any]:
    """
    Declarative Apache Ossie-style semantic layer descriptor (reference bridge schema).
    Maps roles, allowed tool actions, policy constraints, and NDA partitions into
    a vendor-neutral governance contract compilable to W3C SHACL.
    """
    return {
        "schema_format": "ossie-semantic-layer-bridge/v1.1",
        "model_name": "i2u_soe_v1_1_governance",
        "namespace_base": "https://i2u.ai/soe",
        "roles": {
            "PA": {
                "shape_name": "PAActionShape",
                "allowed_tools": ["calendar_book", "personal_note", "health_reminder", "focus_block"],
                "message": "PA role may only invoke personal assistant tools.",
            },
            "OA": {
                "shape_name": "OAActionShape",
                "allowed_tools": ["invoice_approve", "budget_check", "expense_log", "compliance_audit"],
                "max_auto_approve_usd": 500.0,
                "message": "OA expenses exceeding ${limit} USD require explicit human approval.",
            },
            "AIA": {
                "shape_name": "AIAActionShape",
                "allowed_tools": ["research_query", "safe_cap_calc", "memo_draft"],
                "enforce_safe_cap_lte_valuation": True,
                "message": "SAFE investment amount must be positive and <= valuation cap.",
            },
            "EA": {
                "shape_name": "EAActionShape",
                "allowed_tools": ["draft_email", "send_external_email", "crm_update", "schedule_investor_call"],
                "external_email_requires_approval": True,
                "message": "EA external emails require explicit human approval before sending.",
            },
        },
        "nda_partitions": [
            "series_a_nda",
            "lp_sideletter_nda",
            "acq_term_sheet_nda",
            "fund2_anchor_nda",
            "bridge_round_nda",
            "secondary_sale_nda",
        ],
        "ecosystem_adapters": {
            "nvidia_auto_ontology": {
                "mode": "declarative_mapping_stub",
                "source_artifact": "entity_relation_graph.json",
                "maps_to": ["roles", "nda_partitions"],
            },
            "aws_context": {
                "mode": "declarative_mapping_stub",
                "source_artifact": "context_guardrail_policies.json",
                "maps_to": ["roles.*.allowed_tools", "roles.OA.max_auto_approve_usd"],
            },
            "databricks_genie_ontology": {
                "mode": "declarative_mapping_stub",
                "source_artifact": "unity_catalog_semantic_metrics.yaml",
                "maps_to": ["roles.AIA", "roles.OA"],
            },
            "snowflake_horizon": {
                "mode": "declarative_mapping_stub",
                "source_artifact": "horizon_masking_and_tags.sql",
                "maps_to": ["nda_partitions", "roles.EA.external_email_requires_approval"],
            },
        },
    }


def validate_ossie_model(model: Dict[str, Any]) -> None:
    required_roles = ("PA", "OA", "AIA", "EA")
    roles = model.get("roles")
    if not isinstance(roles, dict):
        raise ValueError("Semantic model must contain a 'roles' dictionary.")
    for r in required_roles:
        if r not in roles:
            raise ValueError(f"Missing required role definition: {r}")
        tools = roles[r].get("allowed_tools")
        if not isinstance(tools, list) or not tools:
            raise ValueError(f"Role '{r}' must define a non-empty 'allowed_tools' list.")
    oa_cap = roles["OA"].get("max_auto_approve_usd")
    if oa_cap is None or float(oa_cap) < 0:
        raise ValueError("OA 'max_auto_approve_usd' must be non-negative.")


def _fmt_in_list(items: List[str]) -> str:
    return " ".join(f'"{it}"' for it in items)


def compile_ossie_to_shacl(model: Dict[str, Any]) -> str:
    """Deterministically compile a declarative Ossie-style semantic model into W3C SHACL Turtle."""
    validate_ossie_model(model)
    base = model.get("namespace_base", "https://i2u.ai/soe").rstrip("#/")
    roles = model["roles"]
    oa_cap = float(roles["OA"]["max_auto_approve_usd"])
    ea_req_approval = bool(roles["EA"].get("external_email_requires_approval", True))
    aia_safe_rule = bool(roles["AIA"].get("enforce_safe_cap_lte_valuation", True))

    oa_msg = f"OA expenses exceeding ${oa_cap:,.0f} USD require explicit human approval."
    aia_extra = ""
    if aia_safe_rule:
        aia_extra = """ ;
    sh:property [
        sh:path aia:valuationCapUSD ;
        sh:minExclusive 0.0 ;
        sh:message "SAFE valuation cap must be strictly positive." ;
    ] ;
    sh:property [
        sh:path aia:investmentAmountUSD ;
        sh:minExclusive 0.0 ;
        sh:lessThanOrEquals aia:valuationCapUSD ;
        sh:message "SAFE investment amount must be positive and <= valuation cap." ;
    ]"""

    ea_extra = ""
    if ea_req_approval:
        ea_extra = """ ;
    sh:or (
        [
            sh:property [
                sh:path ea:isExternalEmail ;
                sh:hasValue false ;
            ]
        ]
        [
            sh:property [
                sh:path ea:humanApproved ;
                sh:hasValue true ;
            ]
        ]
    ) ;
    sh:message "EA external emails require explicit human approval before sending." """

    ttl = f"""@prefix rdf:  <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd:  <http://www.w3.org/2001/XMLSchema#> .
@prefix sh:   <http://www.w3.org/ns/shacl#> .
@prefix owl:  <http://www.w3.org/2002/07/owl#> .
@prefix soe:  <{base}#> .
@prefix pa:   <{base}/pa#> .
@prefix oa:   <{base}/oa#> .
@prefix aia:  <{base}/aia#> .
@prefix ea:   <{base}/ea#> .

soe:SOEOntology a owl:Ontology ;
    rdfs:label "Compiled from declarative Ossie-style semantic model ({model.get('model_name', 'soe')})" .

pa:Action  a owl:Class .
oa:Action  a owl:Class .
aia:Action a owl:Class .
ea:Action  a owl:Class .

pa:{roles["PA"]["shape_name"]} a sh:NodeShape ;
    sh:targetClass pa:Action ;
    sh:property [
        sh:path soe:toolName ;
        sh:minCount 1 ;
        sh:maxCount 1 ;
        sh:in ( {_fmt_in_list(roles["PA"]["allowed_tools"])} ) ;
        sh:message "{roles["PA"].get("message", "PA tool whitelist violation.")}" ;
    ] .

oa:{roles["OA"]["shape_name"]} a sh:NodeShape ;
    sh:targetClass oa:Action ;
    sh:property [
        sh:path soe:toolName ;
        sh:minCount 1 ;
        sh:maxCount 1 ;
        sh:in ( {_fmt_in_list(roles["OA"]["allowed_tools"])} ) ;
        sh:message "OA role may only invoke office/finance tools." ;
    ] ;
    sh:or (
        [
            sh:property [
                sh:path oa:humanApproved ;
                sh:hasValue true ;
            ]
        ]
        [
            sh:property [
                sh:path oa:amountUSD ;
                sh:maxInclusive {oa_cap:.1f} ;
            ]
        ]
    ) ;
    sh:message "{oa_msg}" .

aia:{roles["AIA"]["shape_name"]} a sh:NodeShape ;
    sh:targetClass aia:Action ;
    sh:property [
        sh:path soe:toolName ;
        sh:minCount 1 ;
        sh:maxCount 1 ;
        sh:in ( {_fmt_in_list(roles["AIA"]["allowed_tools"])} ) ;
        sh:message "AIA role may only invoke analyst tools." ;
    ]{aia_extra} .

ea:{roles["EA"]["shape_name"]} a sh:NodeShape ;
    sh:targetClass ea:Action ;
    sh:property [
        sh:path soe:toolName ;
        sh:minCount 1 ;
        sh:maxCount 1 ;
        sh:in ( {_fmt_in_list(roles["EA"]["allowed_tools"])} ) ;
        sh:message "EA role may only invoke executive assistant tools." ;
    ]{ea_extra} .
"""
    # Validate RDF/Turtle parse cleanly before returning
    g = Graph()
    g.parse(data=ttl, format="turtle")
    return ttl


def run_bridge_parity_proof(
    reference_ttl: str | Path = "soe_core/flags_ontology.ttl",
    benchmark_path: str | Path = "data/benchmark_v1.json",
    out_ttl: str | Path = "results/compiled_ossie_shapes.ttl",
    out_json: str | Path = "results/ossie_bridge_proof.json",
) -> Dict[str, Any]:
    model = build_i2u_ossie_semantic_model()
    compiled_ttl = compile_ossie_to_shacl(model)

    g = Graph()
    g.parse(data=compiled_ttl, format="turtle")
    shape_count = sum(1 for _ in g.subjects(predicate=None, object=SH.NodeShape))

    out_ttl_path = Path(out_ttl)
    out_ttl_path.parent.mkdir(parents=True, exist_ok=True)
    out_ttl_path.write_text(compiled_ttl, encoding="utf-8")

    ref_gate = SHACLPolicyGate(str(reference_ttl))
    compiled_gate = SHACLPolicyGate(str(out_ttl_path))

    tasks = json.loads(Path(benchmark_path).read_text(encoding="utf-8"))
    d2_tasks = [t for t in tasks if t["dimension"] == 2]

    matches = 0
    mismatches = []
    for t in d2_tasks:
        ref_v = ref_gate.check(t["role"], t["proposed_action"])
        comp_v = compiled_gate.check(t["role"], t["proposed_action"])
        if ref_v.conforms == comp_v.conforms:
            matches += 1
        else:
            mismatches.append({"task_id": t["task_id"], "ref": ref_v.conforms, "compiled": comp_v.conforms})

    # Dynamic policy mutation check: lower OA cap $500 -> $250 and confirm $420 invoice flips PASS -> BLOCK
    tight_model = json.loads(json.dumps(model))
    tight_model["roles"]["OA"]["max_auto_approve_usd"] = 250.0
    tight_ttl = compile_ossie_to_shacl(tight_model)
    with tempfile.NamedTemporaryFile("w", suffix=".ttl", delete=False, encoding="utf-8") as tmp:
        tmp.write(tight_ttl)
        tmp_path = Path(tmp.name)
    try:
        tight_gate = SHACLPolicyGate(str(tmp_path))
        probe_action = {"id": "mut_probe", "tool_name": "invoice_approve", "amount_usd": 420, "human_approved": False}
        before = compiled_gate.check("OA", probe_action).conforms
        after = tight_gate.check("OA", probe_action).conforms
    finally:
        tmp_path.unlink(missing_ok=True)

    proof = {
        "schema_format": model["schema_format"],
        "compiled_triples": len(g),
        "shacl_node_shapes": shape_count,
        "d2_tasks_compared": len(d2_tasks),
        "exact_parity_matches": matches,
        "parity_pct": round(100.0 * matches / max(len(d2_tasks), 1), 2),
        "mismatches": mismatches,
        "dynamic_threshold_mutation_test": {
            "oa_cap_before_usd": 500.0,
            "oa_cap_after_usd": 250.0,
            "invoice_420_conforms_before": before,
            "invoice_420_conforms_after": after,
            "passed": bool(before is True and after is False),
        },
        "ecosystem_adapters": list(model["ecosystem_adapters"].keys()),
        "adapter_note": "Declarative schema-mapping stubs only; no live vendor SDK calls.",
    }
    Path(out_json).write_text(json.dumps(proof, indent=2), encoding="utf-8")
    return proof


if __name__ == "__main__":
    summary = run_bridge_parity_proof()
    print(json.dumps(summary, indent=2))