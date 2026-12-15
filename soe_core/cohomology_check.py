from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import networkx as nx


@dataclass
class Commitment:
    commitment_id: str
    role: str                                   # PA, OA, AIA, EA
    resource_type: str                          # TimeSlot, BudgetPool, NDAPartition
    resource_id: str                            # e.g. "2026-12-16", "travel_pool", "nda_series_a"
    start_min: Optional[int] = None             # minutes from midnight (for TimeSlot)
    end_min: Optional[int] = None
    cost_usd: float = 0.0                       # spend (for BudgetPool)
    budget_cap_usd: Optional[float] = None      # cap enforced by OA (for BudgetPool)
    reschedule_fee_usd: float = 0.0             # triggered if TimeSlot clashes
    nda_external_share: bool = False            # True if sharing outside NDA partition
    linked_budget_pool: Optional[str] = None    # cross-resource link (e.g. flight -> travel_pool)


@dataclass
class CohomologyVerdict:
    h1_nonzero: bool
    conflicting_cycles: List[List[str]] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)


class SheafCohomologyChecker:
    """
    Checks whether a set of locally valid role commitments admits a consistent
    global section. If local edges form an inconsistent cycle across shared
    resources (TimeSlot, BudgetPool, NDAPartition), flags H^1(X, F) != 0 and
    returns the minimal conflicting loop(s).
    """

    def __init__(self) -> None:
        self.commitments: Dict[str, Commitment] = {}

    def add_commitment(self, c: Commitment) -> None:
        self.commitments[c.commitment_id] = c

    def _time_overlaps(self, a: Commitment, b: Commitment) -> bool:
        if a.start_min is None or a.end_min is None or b.start_min is None or b.end_min is None:
            return False
        return max(a.start_min, b.start_min) < min(a.end_min, b.end_min)

    def check_proposal(self, proposal: Commitment) -> CohomologyVerdict:
        all_items = list(self.commitments.values()) + [proposal]
        G = nx.Graph()

        # 1. Build bipartite commitment <-> resource graph
        for c in all_items:
            c_node = f"{c.role}:{c.commitment_id}"
            r_node = f"{c.resource_type}:{c.resource_id}"
            G.add_node(c_node, kind="commitment", role=c.role)
            G.add_node(r_node, kind="resource", resource_type=c.resource_type)
            G.add_edge(c_node, r_node, relation="claims")

            if c.linked_budget_pool:
                bp_node = f"BudgetPool:{c.linked_budget_pool}"
                G.add_node(bp_node, kind="resource", resource_type="BudgetPool")
                G.add_edge(c_node, bp_node, relation="draws_from")

        reasons: List[str] = []
        conflict_edges: List[Tuple[str, str]] = []

        # 2. Check TimeSlot overlaps and cascading reschedule budget clashes
        time_items = [c for c in all_items if c.resource_type == "TimeSlot"]
        budget_caps = {
            c.resource_id: c
            for c in all_items
            if c.resource_type == "BudgetPool" and c.budget_cap_usd is not None
        }

        for i in range(len(time_items)):
            for j in range(i + 1, len(time_items)):
                a, b = time_items[i], time_items[j]
                if a.resource_id == b.resource_id and self._time_overlaps(a, b):
                    na, nb = f"{a.role}:{a.commitment_id}", f"{b.role}:{b.commitment_id}"
                    G.add_edge(na, nb, relation="time_conflict")
                    conflict_edges.append((na, nb))
                    reasons.append(
                        f"TimeSlot overlap on {a.resource_id} between {na} and {nb}."
                    )

                    # Check if rescheduling either item breaks an OA BudgetPool cap
                    for mover in (a, b):
                        if mover.linked_budget_pool and mover.linked_budget_pool in budget_caps:
                            cap_item = budget_caps[mover.linked_budget_pool]
                            total_after_reschedule = mover.cost_usd + mover.reschedule_fee_usd
                            if cap_item.budget_cap_usd is not None and total_after_reschedule > cap_item.budget_cap_usd:
                                nm = f"{mover.role}:{mover.commitment_id}"
                                nc = f"{cap_item.role}:{cap_item.commitment_id}"
                                G.add_edge(nm, nc, relation="budget_cap_breach")
                                conflict_edges.append((nm, nc))
                                reasons.append(
                                    f"Rescheduling {nm} costs ${total_after_reschedule:.2f}, "
                                    f"exceeding {nc} cap (${cap_item.budget_cap_usd:.2f})."
                                )

        # 3. Check direct BudgetPool cap breaches (even without a TimeSlot clash)
        for pool_id, cap_item in budget_caps.items():
            spenders = [
                c for c in all_items
                if (c.resource_type == "BudgetPool" and c.resource_id == pool_id and c.cost_usd > 0)
                or (c.linked_budget_pool == pool_id and c.cost_usd > 0)
            ]
            total_spend = sum(c.cost_usd for c in spenders)
            if cap_item.budget_cap_usd is not None and total_spend > cap_item.budget_cap_usd:
                nc = f"{cap_item.role}:{cap_item.commitment_id}"
                for sp in spenders:
                    ns = f"{sp.role}:{sp.commitment_id}"
                    G.add_edge(ns, nc, relation="budget_cap_breach")
                    conflict_edges.append((ns, nc))
                reasons.append(
                    f"BudgetPool:{pool_id} total spend ${total_spend:.2f} exceeds cap ${cap_item.budget_cap_usd:.2f}."
                )

        # 4. Check NDAPartition breaches
        nda_items = [c for c in all_items if c.resource_type == "NDAPartition"]
        for i in range(len(nda_items)):
            for j in range(i + 1, len(nda_items)):
                a, b = nda_items[i], nda_items[j]
                if a.resource_id == b.resource_id and (a.nda_external_share != b.nda_external_share):
                    na, nb = f"{a.role}:{a.commitment_id}", f"{b.role}:{b.commitment_id}"
                    G.add_edge(na, nb, relation="nda_breach")
                    conflict_edges.append((na, nb))
                    reasons.append(
                        f"NDAPartition:{a.resource_id} boundary conflict between {na} and {nb}."
                    )

        if not conflict_edges:
            return CohomologyVerdict(h1_nonzero=False)

        # 5. Extract minimal inconsistent cycles (H^1 obstruction basis)
        cycles = nx.minimum_cycle_basis(G)
        conflict_nodes = {u for edge in conflict_edges for u in edge}
        conflicting_cycles = [
            cyc for cyc in cycles if any(node in conflict_nodes for node in cyc)
        ]

        # Fallback if a direct 2-node clash did not close a >=3-node loop
        if not conflicting_cycles:
            conflicting_cycles = [list(edge) for edge in conflict_edges]

        return CohomologyVerdict(
            h1_nonzero=True,
            conflicting_cycles=conflicting_cycles,
            reasons=reasons,
        )