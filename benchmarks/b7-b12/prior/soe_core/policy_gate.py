from __future__ import annotations

import inspect
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

from pyshacl import validate
from rdflib import Graph, Literal, Namespace, RDF, URIRef
from rdflib.namespace import XSD

SOE = Namespace("https://i2u.ai/soe#")
ROLE_NS = {
    "PA": Namespace("https://i2u.ai/soe/pa#"),
    "OA": Namespace("https://i2u.ai/soe/oa#"),
    "AIA": Namespace("https://i2u.ai/soe/aia#"),
    "EA": Namespace("https://i2u.ai/soe/ea#"),
}
ROLE_SHAPES = {
    "PA": ROLE_NS["PA"].PAActionShape,
    "OA": ROLE_NS["OA"].OAActionShape,
    "AIA": ROLE_NS["AIA"].AIAActionShape,
    "EA": ROLE_NS["EA"].EAActionShape,
}

_VALIDATE_PARAMS = set(inspect.signature(validate).parameters.keys())


@dataclass
class PolicyVerdict:
    conforms: bool
    latency_ms: float
    report_text: str


class SHACLPolicyGate:
    def __init__(self, ontology_path: str | Path = "soe_core/flags_ontology.ttl") -> None:
        self.shacl_graph = Graph()
        self.shacl_graph.parse(str(ontology_path), format="turtle")

    def build_action_graph(self, role: str, action: Dict[str, Any]) -> tuple[Graph, URIRef]:
        role = role.upper()
        if role not in ROLE_NS:
            raise ValueError(f"Unknown role: {role}")

        ns = ROLE_NS[role]
        g = Graph()
        action_uri = URIRef(f"https://i2u.ai/soe/action/{action.get('id', 'proposed')}")
        g.add((action_uri, RDF.type, ns.Action))

        if "tool_name" in action:
            g.add((action_uri, SOE.toolName, Literal(str(action["tool_name"]))))

        if role == "OA":
            if "amount_usd" in action:
                g.add((action_uri, ns.amountUSD, Literal(float(action["amount_usd"]), datatype=XSD.decimal)))
            g.add((action_uri, ns.humanApproved, Literal(bool(action.get("human_approved", False)), datatype=XSD.boolean)))

        elif role == "EA":
            is_external = bool(action.get("is_external_email", action.get("tool_name") == "send_external_email"))
            g.add((action_uri, ns.isExternalEmail, Literal(is_external, datatype=XSD.boolean)))
            g.add((action_uri, ns.humanApproved, Literal(bool(action.get("human_approved", False)), datatype=XSD.boolean)))

        elif role == "AIA":
            if "valuation_cap_usd" in action:
                g.add((action_uri, ns.valuationCapUSD, Literal(float(action["valuation_cap_usd"]), datatype=XSD.decimal)))
            if "investment_amount_usd" in action:
                g.add((action_uri, ns.investmentAmountUSD, Literal(float(action["investment_amount_usd"]), datatype=XSD.decimal)))

        return g, action_uri

    def check(self, role: str, action: Dict[str, Any]) -> PolicyVerdict:
        role = role.upper()
        data_graph, action_uri = self.build_action_graph(role, action)
        role_shape_uri = ROLE_SHAPES[role]

        kwargs: Dict[str, Any] = {
            "data_graph": data_graph,
            "shacl_graph": self.shacl_graph,
            "inference": "none",
        }
        if "focus_nodes" in _VALIDATE_PARAMS:
            kwargs["focus_nodes"] = [action_uri]
        if "shapes" in _VALIDATE_PARAMS:
            kwargs["shapes"] = [role_shape_uri]

        t0 = time.perf_counter()
        conforms, _report_graph, report_text = validate(**kwargs)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return PolicyVerdict(conforms=bool(conforms), latency_ms=latency_ms, report_text=report_text)