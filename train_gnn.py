import json
import re
import argparse
import warnings
import numpy as np
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, Linear as HeteroLinear
from torch_geometric.nn.conv import SAGEConv, GATConv
from torch_geometric.utils import negative_sampling

warnings.filterwarnings("ignore")

LAYER_MAP = {
    "OEM":              "L1_Physical",
    "Supplier":         "L1_Physical",
    "Component":        "L1_Physical",
    "RawMaterial":      "L1_Physical",
    "Region":           "L2_Geographic",
    "Facility":         "L2_Geographic",
    "LogisticsNode":    "L2_Geographic",
    "RiskEvent":        "L3_Risk",
    "PolicyEvent":      "L3_Risk",
    "BankruptcyEvent":  "L3_Risk",
    "FinancialImpact":  "L4_Financial",
}

LAYER_ORDER = ["L1_Physical", "L2_Geographic", "L3_Risk", "L4_Financial"]
LAYER_IDX   = {L: i for i, L in enumerate(LAYER_ORDER)}

RISK_NODE_TYPES   = {"RiskEvent", "PolicyEvent", "BankruptcyEvent"}
TARGET_NODE_TYPES = {
    "Supplier",       # Which suppliers are most exposed?
    "OEM",            # Which OEMs face disruption risk?
    "Region",         # Which regions are risk hotspots?
    "Facility",       # Which facilities are single points of failure?
    "LogisticsNode",  # Which logistics routes are vulnerable?
}
CAUSAL_FLOW_ORDER = ["L3_Risk", "L2_Geographic", "L1_Physical", "L4_Financial"]


# ══════════════════════════════════════════════════════════════════════════════
#  LABEL GENERATORS  —  derive training labels from graph structure
# ══════════════════════════════════════════════════════════════════════════════

class LabelGenerator:
    """
    Derives training labels for all 5 objectives from the augmented
    HeteroData graph.  No external supervision needed — labels come from
    graph topology, edge attributes, and node text patterns.
    """

    def __init__(self, data: HeteroData, hin_dir: str = "hin_graph_out"):
        self.data    = data
        self.hin_dir = Path(hin_dir)

    # ── Obj 1: Risk Score (CONTINUOUS regression) ──────────────────────────

    def generate_risk_labels(self, max_hops: int = 4,
                             decay: float = 0.7) -> Dict[str, torch.Tensor]:
        """
        CONTINUOUS risk exposure score (0.0–1.0) per Supplier/OEM node.

        v3 FIX: decay=0.7 (was 0.5 which capped all scores at 0.5).
        Now 1-hop with conf=0.9 scores 0.63, 2-hop scores 0.44, 3-hop 0.31.
        This gives the model a full [0, 1] range to learn from.

        Score(v) = max over all risk sources r of:
            confidence(r→...→v) × decay^(hops(r,v))

        Returns {node_type: continuous_labels_tensor} for all target node types.
        """
        print("\n  Generating risk score labels (continuous, v3)...")

        # Build weighted adjacency: (src_type, src_idx) → [(dst_type, dst_idx, conf)]
        adj_weighted = defaultdict(list)
        for src_t, rel, dst_t in self.data.edge_types:
            if "sim_" in rel:
                continue  # skip similarity edges for risk propagation
            ei = self.data[src_t, rel, dst_t].edge_index
            ea = None
            if hasattr(self.data[src_t, rel, dst_t], "edge_attr"):
                ea = self.data[src_t, rel, dst_t].edge_attr
            for idx in range(ei.size(1)):
                s, d = int(ei[0, idx]), int(ei[1, idx])
                conf = float(ea[idx, 0]) if ea is not None else 0.8
                adj_weighted[(src_t, s)].append((dst_t, d, conf))
                adj_weighted[(dst_t, d)].append((src_t, s, conf))

        # Weighted BFS from risk nodes with distance-decayed scores
        scores = defaultdict(float)  # (type, idx) → max score
        risk_seeds = {}
        for rt in RISK_NODE_TYPES:
            if rt not in self.data.node_types:
                continue
            for i in range(self.data[rt].num_nodes):
                risk_seeds[(rt, i)] = 1.0
                scores[(rt, i)] = 1.0

        # Dijkstra-like propagation: track best score reaching each node
        frontier = list(risk_seeds.items())  # [(node_key, score)]
        visited_best = dict(risk_seeds)

        for hop in range(max_hops):
            next_frontier = []
            for (node_key, parent_score) in frontier:
                for nbr_t, nbr_i, conf in adj_weighted.get(node_key, []):
                    nbr_key = (nbr_t, nbr_i)
                    # Score decays by distance AND edge confidence
                    propagated = parent_score * decay * conf
                    if propagated > scores.get(nbr_key, 0):
                        scores[nbr_key] = propagated
                        next_frontier.append((nbr_key, propagated))
            frontier = next_frontier

        # Generate labels for target types
        labels = {}
        for nt in TARGET_NODE_TYPES:
            if nt not in self.data.node_types:
                continue
            n = self.data[nt].num_nodes
            y = torch.zeros(n, dtype=torch.float)
            for i in range(n):
                y[i] = min(scores.get((nt, i), 0.0), 1.0)

            # Print distribution stats
            nonzero = (y > 0).sum().item()
            high = (y > 0.5).sum().item()
            print(f"    {nt}: {n} nodes, {nonzero} with score>0, "
                  f"{high} high-risk (>0.5)")
            print(f"      min={y.min():.3f}  mean={y.mean():.3f}  "
                  f"max={y.max():.3f}  std={y.std():.3f}")
            labels[nt] = y

        return labels

    # ── Obj 2: Cascade Reach (distance-decayed multi-label) ────────────────

    def generate_cascade_reach_labels(self,
                                      max_hops: int = 2,
                                      decay: float = 0.5
                                      ) -> Dict[str, torch.Tensor]:
        """
        For each RiskEvent, trace causal edges to find which OEMs are
        reachable, with DISTANCE DECAY so nearby OEMs score higher.

        v6 FIX: Was binary (1.0 for any reachable OEM within 5 hops),
        which made every risk event reach nearly every OEM = trivial task.
        Now: score = decay^hops, max_hops=3, so only close OEMs score high.
        """
        print("\n  Generating cascade reach labels (distance-decayed)...")

        if "OEM" not in self.data.node_types:
            return {}

        n_oems = self.data["OEM"].num_nodes

        # Build directed adjacency for causal flow only
        directed_adj = defaultdict(set)
        for src_t, rel, dst_t in self.data.edge_types:
            if "sim_" in rel:
                continue
            ei = self.data[src_t, rel, dst_t].edge_index
            for idx in range(ei.size(1)):
                s, d = int(ei[0, idx]), int(ei[1, idx])
                directed_adj[(src_t, s)].add((dst_t, d))

        labels = {}
        for rt in RISK_NODE_TYPES:
            if rt not in self.data.node_types:
                continue
            n_risk = self.data[rt].num_nodes
            y = torch.zeros(n_risk, n_oems, dtype=torch.float)

            for ri in range(n_risk):
                # BFS with distance decay
                visited = set()
                frontier = {(rt, ri)}
                for hop in range(max_hops):
                    next_f = set()
                    hop_score = decay ** (hop + 1)
                    for node in frontier:
                        for nbr in directed_adj.get(node, set()):
                            if nbr not in visited:
                                visited.add(nbr)
                                next_f.add(nbr)
                                if nbr[0] == "OEM":
                                    # Take max score (closest path wins)
                                    y[ri, nbr[1]] = max(
                                        y[ri, nbr[1]].item(), hop_score)
                    frontier = next_f

            # Stats
            nonzero = (y > 0).sum().item()
            high = (y > 0.5).sum().item()
            total_entries = n_risk * n_oems
            print(f"    {rt}: {n_risk} triggers, {nonzero} reachable entries "
                  f"({100*nonzero/max(total_entries,1):.1f}%), "
                  f"{high} high-confidence (>0.5)")
            labels[rt] = y

        return labels

    # ── Obj 3: Cascade Path (edge activation labels) ─────────────────────────

    def generate_cascade_path_labels(
        self, edges_csv: Optional[str] = None
    ) -> Dict[str, torch.Tensor]:
        """
        For each edge type, generate a binary label: is this edge part of a
        cascade chain?  Uses doc_id co-occurrence — edges from the same
        document involving a RiskEvent are co-activated.

        v2 FIX: The structural heuristic now uses THREE criteria instead of
        the blanket "any cross-layer or risk-touching edge" rule that caused
        ~95% activation.  An edge is positive ONLY if:
          (a) it touches a risk node AND has confidence > 0.8, OR
          (b) it's a cross-layer bridge with confidence > 0.85, OR
          (c) it has the is_cycle flag set (feedback loop edges)
        This typically yields 20-40% positive rate — enough signal for BPR.
        """
        print("\n  Generating cascade path labels (v2)...")

        # Try multiple possible CSV locations (handles Windows/Linux paths)
        csv_candidates = []
        if edges_csv:
            csv_candidates.append(Path(edges_csv))
        csv_candidates.extend([
            self.hin_dir / "hin_edges.csv",
            Path("hin_output") / "hin_edges.csv",
            Path("hin_output/hin_edges.csv"),
        ])
        doc_edge_map = set()
        for cp in csv_candidates:
            doc_edge_map = self._load_doc_edge_map(cp)
            if doc_edge_map:
                break

        labels = {}
        total_pos, total_neg = 0, 0
        for src_t, rel, dst_t in self.data.edge_types:
            if "sim_" in rel:
                continue  # Skip metapath similarity edges

            ei = self.data[src_t, rel, dst_t].edge_index
            ne = ei.size(1)
            y  = torch.zeros(ne, dtype=torch.float)

            csv_matched = False
            if doc_edge_map:
                # Use doc_id co-occurrence with risk nodes
                for idx in range(ne):
                    s, d = int(ei[0, idx]), int(ei[1, idx])
                    edge_key = (src_t, s, rel, dst_t, d)
                    if edge_key in doc_edge_map:
                        y[idx] = 1.0
                csv_matched = y.sum().item() > 0

            if not csv_matched:
                # v2 IMPROVED heuristic: multi-criteria with higher thresholds
                src_layer = LAYER_MAP.get(src_t, "")
                dst_layer = LAYER_MAP.get(dst_t, "")
                touches_risk = (src_t in RISK_NODE_TYPES or
                                dst_t in RISK_NODE_TYPES)
                is_cross_layer = (src_layer != dst_layer)

                if hasattr(self.data[src_t, rel, dst_t], "edge_attr"):
                    ea = self.data[src_t, rel, dst_t].edge_attr
                    conf = ea[:, 0]  # confidence column
                    is_cycle_flag = ea[:, 2] if ea.shape[1] > 2 else torch.zeros(ne)

                    # Criterion (a): risk-touching + high confidence
                    if touches_risk:
                        y = (conf > 0.85).float()
                    # Criterion (b): cross-layer bridge + very high confidence
                    elif is_cross_layer:
                        y = (conf > 0.90).float()
                    # Criterion (c): cycle/feedback edges
                    else:
                        y = (is_cycle_flag > 0.5).float()
                else:
                    # No edge attrs: only mark risk-touching edges
                    if touches_risk:
                        y = torch.ones(ne, dtype=torch.float) * 0.5
                    # else y stays all zeros (within-layer, non-risk)

            pos = int(y.sum())
            total_pos += pos
            total_neg += (ne - pos)
            if ne > 0:
                labels[(src_t, rel, dst_t)] = y
                pct = 100 * pos / max(ne, 1)
                if pos > 0 or ne <= 50:
                    print(f"    {src_t}-[{rel}]->{dst_t}: "
                          f"{pos}/{ne} activated ({pct:.1f}%)")

        # ── Subsample positives to target ~40% activation ────────────────
        # When CSV tracing marks 95%+ as positive, subsample using
        # recalibrated confidence as selection probability.
        overall_rate = total_pos / max(total_pos + total_neg, 1)
        TARGET_RATE = 0.40
        if overall_rate > 0.60:
            print(f"\n    ⚠  Overall activation {overall_rate:.1%} > 60% — "
                  f"subsampling to ~{TARGET_RATE:.0%}")
            rng = torch.Generator().manual_seed(42)
            new_pos, new_neg = 0, 0
            for edge_key in labels:
                src_t, rel, dst_t = edge_key
                y = labels[edge_key]
                pos_mask = y > 0.5
                n_pos = pos_mask.sum().item()
                n_total = len(y)
                if n_pos == 0 or n_pos == n_total:
                    new_pos += n_pos
                    new_neg += (n_total - n_pos)
                    continue

                # Keep fraction of positives based on confidence
                # Higher confidence edges are more likely to stay positive
                if hasattr(self.data[src_t, rel, dst_t], "edge_attr"):
                    conf = self.data[src_t, rel, dst_t].edge_attr[:, 0]
                else:
                    conf = torch.ones(n_total) * 0.5

                # Compute keep probability: scale so overall rate hits target
                desired_pos = int(TARGET_RATE * n_total)
                if n_pos <= desired_pos:
                    new_pos += n_pos
                    new_neg += (n_total - n_pos)
                    continue

                # Use confidence as sampling weight for which positives to keep
                pos_indices = pos_mask.nonzero(as_tuple=True)[0]
                pos_conf = conf[pos_indices]
                # Normalise to probabilities
                keep_prob = pos_conf / pos_conf.sum() * desired_pos
                keep_prob = keep_prob.clamp(0.05, 0.95)
                keep_mask = torch.bernoulli(keep_prob, generator=rng).bool()

                # Update labels
                new_y = y.clone()
                demoted = pos_indices[~keep_mask]
                new_y[demoted] = 0.0
                labels[edge_key] = new_y
                new_pos += int(new_y.sum())
                new_neg += int((new_y == 0).sum())

            print(f"    After subsampling: {new_pos} positive, {new_neg} negative "
                  f"({100*new_pos/max(new_pos+new_neg,1):.1f}%)")
        else:
            print(f"\n    Activation rate {overall_rate:.1%} — no subsampling needed")

        return labels

    def _load_doc_edge_map(self, csv_path) -> set:
        """
        Parse hin_edges.csv to find edges that are part of cascade chains.
        
        v4 FIX: Previous versions marked ALL edges from risk-containing docs,
        but since every doc in this corpus mentions a risk event, that gave
        100% activation. Now we only mark edges that are DIRECTLY on the 
        causal chain within each document:
          - Edges where source OR target is a risk/financial node
          - Cross-layer bridge edges from the same doc as a risk event
        Within-layer physical edges (SUPPLIES, PRODUCES, SOURCES_MATERIAL)
        are only marked if they share a doc_id with a risk node AND at least
        one of their endpoints also appears in a risk-touching edge in that
        same document (i.e., they are part of the propagation chain).
        """
        csv_path = Path(csv_path)
        if not csv_path.exists():
            print(f"    ⚠  {csv_path} not found — using structural heuristic")
            return set()

        import csv as csv_mod

        # ── Step 1: Build node_id → (type, local_index) mapping ──────────
        nid_to_local = {}
        gids_path = self.hin_dir / "nodes" / "type_to_gids.json"
        registry_path = self.hin_dir / "nodes" / "node_registry.json"

        if gids_path.exists() and registry_path.exists():
            with open(gids_path, encoding="utf-8") as fh:
                type_to_gids = json.load(fh)
            with open(registry_path, encoding="utf-8") as fh:
                registry = json.load(fh)

            for ntype, gids in type_to_gids.items():
                sorted_gids = sorted(int(g) for g in gids)
                for local_idx, gid in enumerate(sorted_gids):
                    gid_str = str(gid)
                    if gid_str in registry:
                        info = registry[gid_str]
                        text = info.get("node_text", "") if isinstance(info, dict) else str(info)
                        node_id = f"{ntype}::{text.lower()}"
                        nid_to_local[node_id] = (ntype, local_idx)
            print(f"    Built node_id→local mapping: {len(nid_to_local)} entries")

        # Risk + Financial types (edges touching these are cascade edges)
        CAUSAL_TYPES = RISK_NODE_TYPES | {"FinancialImpact"}
        # Within-layer physical relations that are NOT cascade by default
        PHYSICAL_RELATIONS = {
            "SUPPLIES", "PRODUCES", "SOURCES_MATERIAL", "REQUIRES",
            "DEPENDS_ON", "OPERATES_IN", "LOCATED_IN", "EXTRACTED_IN",
            "OWNS", "OWNED_BY", "SHIPS_VIA", "MANUFACTURES",
            "CONNECTS_TO", "PRODUCES_AT", "PRODUCED_AT",
            # and their reverses
            "rev_SUPPLIES", "rev_PRODUCES", "rev_SOURCES_MATERIAL",
            "rev_REQUIRES", "rev_DEPENDS_ON", "rev_OPERATES_IN",
            "rev_LOCATED_IN", "rev_EXTRACTED_IN", "rev_OWNS",
            "rev_OWNED_BY", "rev_SHIPS_VIA", "rev_MANUFACTURES",
            "rev_CONNECTS_TO", "rev_PRODUCES_AT", "rev_PRODUCED_AT",
        }

        try:
            # ── Step 2: Collect per-doc data ─────────────────────────────
            doc_edges = defaultdict(list)       # doc_id → [row, ...]
            doc_risk_nodes = defaultdict(set)   # doc_id → set of node_ids on causal chain
            
            with open(csv_path, encoding="utf-8") as fh:
                reader = csv_mod.DictReader(fh)
                for row in reader:
                    doc_id = row.get("doc_id", "")
                    if not doc_id:
                        continue
                    doc_edges[doc_id].append(row)
                    
                    src_type = row.get("source_type", "")
                    dst_type = row.get("target_type", "")
                    # Track nodes that touch risk/financial entities
                    if src_type in CAUSAL_TYPES or dst_type in CAUSAL_TYPES:
                        doc_risk_nodes[doc_id].add(row.get("source_node_id", ""))
                        doc_risk_nodes[doc_id].add(row.get("target_node_id", ""))

            # ── Step 3: Mark cascade edges ───────────────────────────────
            activated = set()
            skipped = 0
            for doc_id, edges in doc_edges.items():
                if doc_id not in doc_risk_nodes:
                    continue  # No risk involvement in this doc
                
                causal_nodes = doc_risk_nodes[doc_id]
                
                for row in edges:
                    src_type = row.get("source_type", "")
                    dst_type = row.get("target_type", "")
                    rel = row.get("relation", "")
                    src_nid = row.get("source_node_id", "")
                    dst_nid = row.get("target_node_id", "")
                    
                    # Decide if this edge is part of the cascade
                    is_cascade = False
                    
                    # (a) Edge directly touches a risk/financial node
                    if src_type in CAUSAL_TYPES or dst_type in CAUSAL_TYPES:
                        is_cascade = True
                    # (b) Physical edge where at least one endpoint is on
                    #     the causal chain (connected to a risk node in this doc)
                    elif rel in PHYSICAL_RELATIONS:
                        if src_nid in causal_nodes or dst_nid in causal_nodes:
                            is_cascade = True
                        else:
                            skipped += 1
                    # (c) Any other cross-layer edge
                    else:
                        src_layer = LAYER_MAP.get(src_type, "")
                        dst_layer = LAYER_MAP.get(dst_type, "")
                        if src_layer != dst_layer:
                            is_cascade = True
                    
                    if not is_cascade:
                        skipped += 1
                        continue
                    
                    # Map to local indices
                    src_local = nid_to_local.get(src_nid)
                    dst_local = nid_to_local.get(dst_nid)
                    
                    if src_local and dst_local:
                        activated.add((
                            src_local[0], src_local[1],
                            rel,
                            dst_local[0], dst_local[1],
                        ))

            print(f"    Cascade edges: {len(activated)} activated, "
                  f"{skipped} physical/non-causal skipped")
            return activated
        except Exception as e:
            print(f"    ⚠  Error loading CSV: {e} — using structural heuristic")
            return set()

    # ── Obj 4: Impact Severity (regression labels) ───────────────────────────

    def generate_severity_labels(self) -> Optional[torch.Tensor]:
        """
        Regression labels for FinancialImpact nodes.
        Parses dollar amounts from node text when available;
        falls back to edge confidence as proxy severity.
        """
        print("\n  Generating impact severity labels...")

        if "FinancialImpact" not in self.data.node_types:
            print("    ⚠  FinancialImpact type not in graph")
            return None

        n = self.data["FinancialImpact"].num_nodes

        # Try loading node text from node_registry
        registry_path = self.hin_dir / "nodes" / "node_registry.json"
        amounts = torch.zeros(n, dtype=torch.float)

        if registry_path.exists():
            with open(registry_path, encoding="utf-8") as fh:
                registry = json.load(fh)

            # Build gid -> local_index mapping for FinancialImpact
            gids_path = self.hin_dir / "nodes" / "type_to_gids.json"
            if gids_path.exists():
                with open(gids_path, encoding="utf-8") as fh:
                    type_to_gids = json.load(fh)
                fi_gids = sorted(int(g) for g in type_to_gids.get(
                    "FinancialImpact", []))
                gid_to_local = {g: i for i, g in enumerate(fi_gids)}

                parsed = 0
                for gid_str, info in registry.items():
                    gid = int(gid_str)
                    if gid not in gid_to_local:
                        continue
                    local_idx = gid_to_local[gid]
                    text = info.get("text", "") if isinstance(info, dict) else str(info)
                    amount = self._parse_dollar_amount(text)
                    if amount > 0:
                        amounts[local_idx] = amount
                        parsed += 1
                print(f"    Parsed {parsed}/{n} dollar amounts from node text")

        # Log-transform and normalise for regression stability
        mask_valid = amounts > 0
        if mask_valid.sum() > 0:
            amounts[mask_valid] = torch.log1p(amounts[mask_valid])
            mean_val = amounts[mask_valid].mean()
            std_val  = amounts[mask_valid].std().clamp(min=1e-6)
            amounts[mask_valid] = (amounts[mask_valid] - mean_val) / std_val
            # For nodes without parsed amounts, use 0 (mean) as proxy
            print(f"    Log-normalised: mean={mean_val:.2f}, std={std_val:.2f}")
        else:
            # Fallback: use incoming edge confidence as proxy
            print("    No dollar amounts found — using edge confidence proxy")
            for src_t, rel, dst_t in self.data.edge_types:
                if dst_t != "FinancialImpact":
                    continue
                ei = self.data[src_t, rel, dst_t].edge_index
                if hasattr(self.data[src_t, rel, dst_t], "edge_attr"):
                    ea = self.data[src_t, rel, dst_t].edge_attr
                    for idx in range(ei.size(1)):
                        d = int(ei[1, idx])
                        amounts[d] = max(amounts[d].item(), ea[idx, 0].item())

        return amounts

    @staticmethod
    def _parse_dollar_amount(text: str) -> float:
        """Extract dollar amount from text like '$180M', '$52 million', etc."""
        text = text.lower().replace(",", "")
        patterns = [
            (r'\$\s*([\d.]+)\s*billion', 1e9),
            (r'\$\s*([\d.]+)\s*b\b',     1e9),
            (r'\$\s*([\d.]+)\s*million',  1e6),
            (r'\$\s*([\d.]+)\s*m\b',      1e6),
            (r'€\s*([\d.]+)\s*million',   1e6),
            (r'€\s*([\d.]+)\s*m\b',       1e6),
            (r'\$\s*([\d.]+)\s*thousand',  1e3),
            (r'\$\s*([\d.]+)\s*k\b',       1e3),
            (r'\$\s*([\d.]+)',             1.0),
            (r'([\d.]+)%',                1.0),  # percentage impacts
        ]
        for pattern, multiplier in patterns:
            match = re.search(pattern, text)
            if match:
                try:
                    return float(match.group(1)) * multiplier
                except ValueError:
                    continue
        return 0.0

    # ── Obj 5: Substitution (similarity ranking labels) ──────────────────────

    def generate_substitution_labels(
        self, metapath_dir: str = "metapath_out"
    ) -> Optional[torch.Tensor]:
        """
        Build pairwise similarity ground truth from PathSim matrices
        (SIM1-SIM5: Supplier→Component→Supplier, etc.)
        Returns (num_suppliers, num_suppliers) similarity matrix.
        """
        print("\n  Generating substitution labels...")

        if "Supplier" not in self.data.node_types:
            print("    ⚠  Supplier type not in graph")
            return None

        n = self.data["Supplier"].num_nodes

        # Check for sim_sym edges already in the graph
        sim_key = None
        for src_t, rel, dst_t in self.data.edge_types:
            if src_t == "Supplier" and dst_t == "Supplier" and "sim" in rel:
                sim_key = (src_t, rel, dst_t)
                break

        if sim_key is not None:
            ei = self.data[sim_key].edge_index
            ea = self.data[sim_key].edge_attr
            sim_matrix = torch.zeros(n, n, dtype=torch.float)
            for idx in range(ei.size(1)):
                s, d = int(ei[0, idx]), int(ei[1, idx])
                w = ea[idx, 0].item() if ea is not None else 1.0
                sim_matrix[s, d] = w
                sim_matrix[d, s] = w  # symmetric
            print(f"    Built {n}x{n} similarity matrix from graph edges "
                  f"({int((sim_matrix > 0).sum())} non-zero)")
            return sim_matrix

        # Fallback: try loading from metapath_out
        from scipy.sparse import load_npz as _load_npz
        mp_dir = Path(metapath_dir) / "Supplier"
        sym_file = mp_dir / "combined_similarity_sym.npz"
        if sym_file.exists():
            S = _load_npz(sym_file).toarray()
            S = S[:n, :n]  # clip to actual node count
            print(f"    Loaded from {sym_file}: shape={S.shape}")
            return torch.from_numpy(S.astype(np.float32))

        print("    ⚠  No similarity data found — substitution head "
              "will use structural embedding distance")
        return None


# ══════════════════════════════════════════════════════════════════════════════
#  R-GCN ENCODER  —  Shared backbone with causal masking
# ══════════════════════════════════════════════════════════════════════════════

class CausalRGCNEncoder(nn.Module):
    """
    2-layer heterogeneous R-GCN encoder with:
      - Per-relation-type message passing (HeteroConv)
      - Cycle edge damping (0.3x for is_cycle edges)
      - Cross-layer causal masking (L3→L2→L1→L4 flow enforced)
      - Per-node-type input projection to shared hidden dim
    """

    def __init__(self, metadata, in_dims: Dict[str, int],
                 hidden_dim: int = 128, num_heads: int = 4,
                 dropout: float = 0.2, cycle_damping: float = 0.3):
        super().__init__()
        self.hidden_dim    = hidden_dim
        self.cycle_damping = cycle_damping
        self.dropout       = dropout
        node_types, edge_types = metadata

        # Per-type input projection
        self.input_proj = nn.ModuleDict()
        for nt in node_types:
            dim = in_dims.get(nt, 1)
            self.input_proj[nt] = nn.Sequential(
                nn.Linear(dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )

        # Layer 1: SAGEConv per relation type (efficient, handles heterogeneous)
        conv1_dict = {}
        for src_t, rel, dst_t in edge_types:
            conv1_dict[(src_t, rel, dst_t)] = SAGEConv(
                (hidden_dim, hidden_dim), hidden_dim)
        self.conv1 = HeteroConv(conv1_dict, aggr="sum")
        self.norm1 = nn.ModuleDict({
            nt: nn.LayerNorm(hidden_dim) for nt in node_types
        })

        # Layer 2: GATConv for cross-layer attention
        conv2_dict = {}
        for src_t, rel, dst_t in edge_types:
            conv2_dict[(src_t, rel, dst_t)] = GATConv(
                (hidden_dim, hidden_dim), hidden_dim // num_heads,
                heads=num_heads, concat=True, add_self_loops=False)
        self.conv2 = HeteroConv(conv2_dict, aggr="sum")
        self.norm2 = nn.ModuleDict({
            nt: nn.LayerNorm(hidden_dim) for nt in node_types
        })

    def forward(self, x_dict: Dict[str, torch.Tensor],
                edge_index_dict: Dict[Tuple, torch.Tensor],
                edge_attr_dict: Optional[Dict] = None) -> Dict[str, torch.Tensor]:

        # Input projection per type
        h = {}
        for nt, x in x_dict.items():
            if nt in self.input_proj:
                h[nt] = self.input_proj[nt](x)
            else:
                h[nt] = x

        # Edge dropout during training (prevents memorising structure)
        ei_dict = self._drop_edges(edge_index_dict)

        # Layer 1
        h1 = self.conv1(h, ei_dict)
        h = {nt: F.relu(self.norm1[nt](h1.get(nt, h[nt])) + h[nt])
             for nt in h}
        h = {nt: F.dropout(v, p=self.dropout, training=self.training)
             for nt, v in h.items()}

        # Layer 2 with causal masking (also edge-dropped)
        masked_ei = self._apply_causal_mask(ei_dict, edge_attr_dict)
        h2 = self.conv2(h, masked_ei)
        h = {nt: F.relu(self.norm2[nt](h2.get(nt, h[nt])) + h[nt])
             for nt in h}

        return h

    def _drop_edges(self, edge_index_dict: Dict[Tuple, torch.Tensor],
                    drop_rate: float = 0.2) -> Dict[Tuple, torch.Tensor]:
        """
        Randomly drop 20% of edges during training to prevent the model
        from memorising graph structure instead of learning to generalise.
        At eval time, the full graph is used.
        """
        if not self.training:
            return edge_index_dict

        dropped = {}
        for key, ei in edge_index_dict.items():
            if ei.size(1) == 0:
                dropped[key] = ei
                continue
            keep_mask = torch.rand(ei.size(1), device=ei.device) > drop_rate
            dropped[key] = ei[:, keep_mask]
        return dropped

    def _apply_causal_mask(
        self, edge_index_dict, edge_attr_dict
    ) -> Dict[Tuple, torch.Tensor]:
        """
        Apply causal masking: during training, optionally suppress backward
        flow (L4→L3, L1→L3, etc.) and apply cycle damping.
        Returns modified edge_index_dict.
        """
        masked = {}
        for key, ei in edge_index_dict.items():
            src_t, rel, dst_t = key
            src_layer = LAYER_MAP.get(src_t, "")
            dst_layer = LAYER_MAP.get(dst_t, "")

            # Check if this is backward flow (against causal direction)
            if self.training:
                src_cpos = CAUSAL_FLOW_ORDER.index(src_layer) \
                    if src_layer in CAUSAL_FLOW_ORDER else -1
                dst_cpos = CAUSAL_FLOW_ORDER.index(dst_layer) \
                    if dst_layer in CAUSAL_FLOW_ORDER else -1

                # Allow within-layer and forward flow; mask strong backward flow
                # (probabilistic masking: 50% chance of dropping backward edges)
                if (src_cpos > dst_cpos and src_cpos >= 0 and dst_cpos >= 0
                        and src_layer != dst_layer):
                    if torch.rand(1).item() < 0.5:
                        masked[key] = ei[:, :0]  # empty tensor, same shape
                        continue

            masked[key] = ei

        return masked


# ══════════════════════════════════════════════════════════════════════════════
#  PREDICTION HEADS  —  5 task-specific decoders
# ══════════════════════════════════════════════════════════════════════════════

class RiskScoreHead(nn.Module):
    """Obj 1: Node-level binary classification → P(exposed) per node."""

    def __init__(self, hidden_dim: int, dropout: float = 0.2):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.mlp(h).squeeze(-1)


class CascadeReachHead(nn.Module):
    """Obj 2: Multi-label classification → which OEMs get disrupted."""

    def __init__(self, hidden_dim: int, num_oems: int, dropout: float = 0.2):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_oems),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.mlp(h)  # logits, BCE applied outside


class CascadePathHead(nn.Module):
    """
    Obj 3: Edge-level link prediction → P(edge is part of cascade).
    score(u,v) = σ( MLP( h_u ‖ h_v ‖ edge_attr ) )
    """

    def __init__(self, hidden_dim: int, edge_attr_dim: int = 7,
                 dropout: float = 0.2):
        super().__init__()
        input_dim = hidden_dim * 2 + edge_attr_dim
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, h_src: torch.Tensor, h_dst: torch.Tensor,
                edge_attr: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = torch.cat([h_src, h_dst], dim=-1)
        if edge_attr is not None:
            x = torch.cat([x, edge_attr], dim=-1)
        return self.mlp(x).squeeze(-1)


class ImpactSeverityHead(nn.Module):
    """Obj 4: Node-level regression → financial damage magnitude."""

    def __init__(self, hidden_dim: int, dropout: float = 0.2):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.mlp(h).squeeze(-1)


class SubstitutionHead(nn.Module):
    """
    Obj 5: Similarity ranking → project embeddings to metric space
    where similar suppliers are close.  Trained with triplet/BPR loss.
    """

    def __init__(self, hidden_dim: int, embed_dim: int = 64):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(h), p=2, dim=-1)


# ══════════════════════════════════════════════════════════════════════════════
#  MULTI-OBJECTIVE MODEL  —  ties encoder + 5 heads together
# ══════════════════════════════════════════════════════════════════════════════

class CascadeGNN(nn.Module):
    """
    Full multiobjective model:
      Shared R-GCN encoder → 5 task-specific prediction heads
      Combined loss with learned uncertainty weighting (Kendall 2018).
    """

    def __init__(self, metadata, in_dims: Dict[str, int],
                 hidden_dim: int = 128, num_oems: int = 20,
                 edge_attr_dim: int = 7, num_heads: int = 4,
                 dropout: float = 0.2):
        super().__init__()

        self.encoder = CausalRGCNEncoder(
            metadata, in_dims, hidden_dim, num_heads, dropout)

        self.risk_head   = RiskScoreHead(hidden_dim, dropout)
        self.reach_head  = CascadeReachHead(hidden_dim, num_oems, dropout)
        self.path_head   = CascadePathHead(hidden_dim, edge_attr_dim, dropout)
        self.severity_head = ImpactSeverityHead(hidden_dim, dropout)
        self.substitution_head = SubstitutionHead(hidden_dim)

        # Uncertainty weighting: log(σ²) per task (Kendall et al. 2018)
        # L_total = Σ (w_i/(2σ²_i)) * L_i + log(σ_i)
        #
        # v7 FIX: SEPARATE difficulty weights from learnable uncertainty.
        # Previous: negative log_var init caused total loss to go deeply
        # negative (-1.19) because log_var terms dominated when task
        # losses approached zero.
        # Now: log_vars start at 0 (learns uncertainty only).
        #      task_difficulty_weights are FIXED multipliers on the loss.
        # Order: [risk, reach, path, severity, substitution]
        self.log_vars = nn.Parameter(torch.zeros(5))
        self.register_buffer("task_weights", torch.tensor([
            0.8,   # risk: reduced — now covers 5 node types (was 2)
            1.0,   # reach: moderate difficulty
            3.0,   # path: hard — needs 3× gradient
            1.5,   # severity: medium
            3.0,   # substitution: hard
        ]))

    def encode(self, x_dict, edge_index_dict, edge_attr_dict=None):
        return self.encoder(x_dict, edge_index_dict, edge_attr_dict)

    def compute_multitask_loss(
        self,
        h_dict: Dict[str, torch.Tensor],
        data: HeteroData,
        risk_labels: Dict[str, torch.Tensor],
        reach_labels: Dict[str, torch.Tensor],
        path_labels: Dict[str, torch.Tensor],
        severity_labels: Optional[torch.Tensor],
        sub_labels: Optional[torch.Tensor],
        masks: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute all 5 losses and combine with uncertainty weighting.
        Returns (total_loss, {task_name: loss_value}).
        """
        device = self.log_vars.device
        losses = {}

        # ── 1. Risk Score Loss (MSE — per-type normalised) ────────────────
        # Each type contributes equally regardless of node count.
        # F.mse_loss already averages within each type.
        risk_loss = torch.tensor(0.0, device=device)
        n_risk = 0
        for nt in TARGET_NODE_TYPES:
            if nt not in h_dict or nt not in risk_labels:
                continue
            h = h_dict[nt]
            y = risk_labels[nt].to(device)
            mask = masks.get(nt) if masks else None
            if mask is not None:
                mask = mask.to(device)
                h, y = h[mask], y[mask]
            if len(y) > 0:
                logits = self.risk_head(h)
                pred = torch.sigmoid(logits)
                risk_loss = risk_loss + F.mse_loss(pred, y)
                n_risk += 1
        if n_risk > 0:
            risk_loss = risk_loss / n_risk
        losses["risk_score"] = risk_loss.item()

        # ── 2. Cascade Reach Loss (MSE — labels are now distance-decayed) ──
        reach_loss = torch.tensor(0.0, device=device)
        n_reach = 0
        for rt in RISK_NODE_TYPES:
            if rt not in h_dict or rt not in reach_labels:
                continue
            h = h_dict[rt]
            y = reach_labels[rt].to(device)
            # Apply mask to risk nodes too (prevent data leakage)
            mask = masks.get(rt) if masks else None
            if mask is not None:
                mask = mask.to(device)
                h, y = h[mask], y[mask]
            if len(y) > 0:
                logits = self.reach_head(h)
                pred = torch.sigmoid(logits)
                reach_loss = reach_loss + F.mse_loss(pred, y)
                n_reach += 1
        if n_reach > 0:
            reach_loss = reach_loss / n_reach
        losses["cascade_reach"] = reach_loss.item()

        # ── 3. Cascade Path Loss (BPR with negative sampling) ────────────
        # v7 FIX: Sample NON-EXISTENT edges as hard negatives, not just
        # existing edges labeled 0. This teaches the model "these node
        # pairs should NOT have a cascade link at all."
        path_loss = torch.tensor(0.0, device=device)
        n_path = 0
        margin = 0.5
        for edge_key, y in path_labels.items():
            src_t, rel, dst_t = edge_key
            if src_t not in h_dict or dst_t not in h_dict:
                continue
            ei = data[src_t, rel, dst_t].edge_index.to(device)
            y  = y.to(device)
            ea = None
            if hasattr(data[src_t, rel, dst_t], "edge_attr"):
                ea = data[src_t, rel, dst_t].edge_attr.to(device)

            h_s = h_dict[src_t][ei[0]]
            h_d = h_dict[dst_t][ei[1]]
            scores_existing = self.path_head(h_s, h_d, ea)

            pos_mask = y > 0.5
            if pos_mask.sum() == 0:
                continue

            # ── Part A: BPR between positive and negative existing edges ──
            neg_mask = ~pos_mask
            if pos_mask.sum() > 0 and neg_mask.sum() > 0:
                pos_scores = scores_existing[pos_mask]
                neg_scores = scores_existing[neg_mask]
                n_pairs = min(len(pos_scores), len(neg_scores), 256)
                pi = torch.randint(0, len(pos_scores), (n_pairs,), device=device)
                ni = torch.randint(0, len(neg_scores), (n_pairs,), device=device)
                diff = pos_scores[pi] - neg_scores[ni]
                path_loss = path_loss + F.relu(margin - diff).mean()
                n_path += 1

            # ── Part B: Sample non-existent edges as hard negatives ───────
            n_src = data[src_t].num_nodes if hasattr(data[src_t], 'num_nodes') else h_dict[src_t].size(0)
            n_dst = data[dst_t].num_nodes if hasattr(data[dst_t], 'num_nodes') else h_dict[dst_t].size(0)
            n_neg_sample = min(256, int(pos_mask.sum().item()))
            if n_src > 1 and n_dst > 1 and n_neg_sample > 0:
                neg_src = torch.randint(0, n_src, (n_neg_sample,), device=device)
                neg_dst = torch.randint(0, n_dst, (n_neg_sample,), device=device)
                h_neg_s = h_dict[src_t][neg_src]
                h_neg_d = h_dict[dst_t][neg_dst]
                # No edge_attr for non-existent edges — use zeros
                fake_ea = torch.zeros(n_neg_sample, ea.shape[1],
                                      device=device) if ea is not None else None
                neg_sample_scores = self.path_head(h_neg_s, h_neg_d, fake_ea)

                # Positive existing vs non-existent negatives
                pos_scores = scores_existing[pos_mask]
                n_pairs2 = min(len(pos_scores), n_neg_sample, 256)
                pi2 = torch.randint(0, len(pos_scores), (n_pairs2,), device=device)
                ni2 = torch.randint(0, n_neg_sample, (n_pairs2,), device=device)
                diff2 = pos_scores[pi2] - neg_sample_scores[ni2]
                path_loss = path_loss + F.relu(margin - diff2).mean()
                n_path += 1

        if n_path > 0:
            path_loss = path_loss / n_path
        losses["cascade_path"] = path_loss.item()

        # ── 4. Impact Severity Loss (MSE) ────────────────────────────────
        severity_loss = torch.tensor(0.0, device=device)
        if severity_labels is not None and "FinancialImpact" in h_dict:
            h = h_dict["FinancialImpact"]
            y = severity_labels.to(device)
            mask = masks.get("FinancialImpact") if masks else None
            if mask is not None:
                mask = mask.to(device)
                h, y = h[mask], y[mask]
            if len(y) > 0:
                pred = self.severity_head(h)
                severity_loss = F.mse_loss(pred, y)
        losses["impact_severity"] = severity_loss.item()

        # ── 5. Substitution Loss (Triplet / BPR) ────────────────────────
        sub_loss = torch.tensor(0.0, device=device)
        if sub_labels is not None and "Supplier" in h_dict:
            h = h_dict["Supplier"]
            embeds = self.substitution_head(h)
            sim_gt = sub_labels.to(device)

            # Sample triplets: (anchor, positive, negative)
            n_sup = embeds.size(0)
            if n_sup > 2:
                n_triplets = min(512, n_sup * 5)
                anchors = torch.randint(0, n_sup, (n_triplets,), device=device)

                # Vectorised positive/negative selection (no Python loop)
                anchor_sims = sim_gt[anchors]  # (n_triplets, n_sup)
                # Mask out self-similarity for positive selection
                self_mask = torch.zeros_like(anchor_sims)
                self_mask.scatter_(1, anchors.unsqueeze(1), float("-inf"))
                pos_idx = (anchor_sims + self_mask).argmax(dim=1)
                # Mask out self for negative selection
                self_mask_neg = torch.zeros_like(anchor_sims)
                self_mask_neg.scatter_(1, anchors.unsqueeze(1), float("inf"))
                neg_idx = (anchor_sims + self_mask_neg).argmin(dim=1)

                a_emb = embeds[anchors]
                p_emb = embeds[pos_idx]
                n_emb = embeds[neg_idx]

                pos_dist = (a_emb - p_emb).pow(2).sum(-1)
                neg_dist = (a_emb - n_emb).pow(2).sum(-1)
                sub_loss = F.relu(pos_dist - neg_dist + 0.5).mean()

        losses["substitution"] = sub_loss.item()

        # ── Combined loss with uncertainty weighting (v7 fix) ────────────
        # L = Σ task_weight_i × (1/(2σ²_i)) × L_i + log(σ_i)
        #
        # v7 FIX: Separate fixed task_weights from learned log_vars.
        # Clamp log_vars to [-1, 2] — tighter lower bound prevents the
        # log_var terms from creating negative total loss.
        # At log_var=-1: precision=2.72, log term=-1 → net contribution
        #   is 2.72*L_i - 1, which only goes negative if L_i < 0.37.
        # At log_var=0: precision=1.0, log term=0 → pure loss passthrough.
        task_losses = [risk_loss, reach_loss, path_loss,
                       severity_loss, sub_loss]
        total = torch.tensor(0.0, device=device)
        clamped_log_vars = torch.clamp(self.log_vars, -1.0, 2.0)
        for i, loss_i in enumerate(task_losses):
            loss_i_safe = torch.clamp(loss_i, min=0.0)
            precision = torch.exp(-clamped_log_vars[i])
            tw = self.task_weights[i]
            total = total + tw * (precision * loss_i_safe + clamped_log_vars[i])
        total = total * 0.5

        # Stronger regularisation: push log_vars toward 0
        total = total + 0.05 * (clamped_log_vars ** 2).sum()

        losses["total"] = total.item()
        # Report effective weights (task_weight × precision)
        effective_w = (self.task_weights * torch.exp(-clamped_log_vars)).detach().cpu().numpy()
        losses["learned_weights"] = effective_w.tolist()

        return total, losses


# ══════════════════════════════════════════════════════════════════════════════
#  TRAINING ENGINE
# ══════════════════════════════════════════════════════════════════════════════

class Trainer:

    def __init__(self, model: CascadeGNN, data: HeteroData,
                 labels: dict, lr: float = 1e-3,
                 weight_decay: float = 1e-4, device: str = "auto"):

        if device == "auto":
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model  = model.to(self.device)
        self.data   = data.to(self.device)
        self.labels = labels

        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=200, eta_min=1e-6)

        # Prepare x_dict and edge_index_dict
        self.x_dict = {
            nt: self.data[nt].x
            for nt in self.data.node_types
            if hasattr(self.data[nt], "x")
        }
        self.edge_index_dict = {
            (s, r, d): self.data[s, r, d].edge_index
            for s, r, d in self.data.edge_types
        }

    def train_epoch(self) -> Dict[str, float]:
        self.model.train()
        self.optimizer.zero_grad()

        h_dict = self.model.encode(self.x_dict, self.edge_index_dict)

        # Gather train masks
        masks = {}
        for nt in self.data.node_types:
            if hasattr(self.data[nt], "train_mask"):
                masks[nt] = self.data[nt].train_mask

        total_loss, loss_dict = self.model.compute_multitask_loss(
            h_dict, self.data,
            risk_labels     = self.labels["risk"],
            reach_labels    = self.labels["reach"],
            path_labels     = self.labels["path"],
            severity_labels = self.labels["severity"],
            sub_labels      = self.labels["substitution"],
            masks           = masks,
        )

        total_loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        self.scheduler.step()

        return loss_dict

    @torch.no_grad()
    def evaluate(self, split: str = "val") -> Dict[str, float]:
        self.model.eval()
        h_dict = self.model.encode(self.x_dict, self.edge_index_dict)

        mask_key = f"{split}_mask"
        masks = {}
        for nt in self.data.node_types:
            if hasattr(self.data[nt], mask_key):
                masks[nt] = getattr(self.data[nt], mask_key)

        _, loss_dict = self.model.compute_multitask_loss(
            h_dict, self.data,
            risk_labels     = self.labels["risk"],
            reach_labels    = self.labels["reach"],
            path_labels     = self.labels["path"],
            severity_labels = self.labels["severity"],
            sub_labels      = self.labels["substitution"],
            masks           = masks,
        )

        # Additional metrics
        metrics = {f"{split}_{k}": v for k, v in loss_dict.items()
                   if k != "learned_weights"}

        # Risk score: MAE and rank correlation (continuous labels now)
        for nt in TARGET_NODE_TYPES:
            if nt not in h_dict or nt not in self.labels["risk"]:
                continue
            h = h_dict[nt]
            y = self.labels["risk"][nt].to(self.device)
            mask = masks.get(nt)
            if mask is not None:
                mask = mask.to(self.device)
                h, y = h[mask], y[mask]
            if len(y) > 0:
                logits = self.model.risk_head(h)
                pred = torch.sigmoid(logits)
                mae = (pred - y).abs().mean().item()
                metrics[f"{split}_risk_mae_{nt}"] = mae
                # Rank correlation (how well does ordering match?)
                if len(y) > 3:
                    p_rank = pred.argsort().argsort().float()
                    y_rank = y.argsort().argsort().float()
                    corr = torch.corrcoef(torch.stack([p_rank, y_rank]))[0, 1]
                    metrics[f"{split}_risk_rank_corr_{nt}"] = corr.item()

        return metrics

    @torch.no_grad()
    def predict(self) -> Dict:
        """Run full inference, returning predictions for all 5 objectives."""
        self.model.eval()
        h_dict = self.model.encode(self.x_dict, self.edge_index_dict)
        results = {}

        # 1. Risk scores
        risk_scores = {}
        for nt in TARGET_NODE_TYPES:
            if nt in h_dict:
                logits = self.model.risk_head(h_dict[nt])
                risk_scores[nt] = torch.sigmoid(logits).cpu().numpy()
        results["risk_scores"] = risk_scores

        # 2. Cascade reach
        reach = {}
        for rt in RISK_NODE_TYPES:
            if rt in h_dict:
                logits = self.model.reach_head(h_dict[rt])
                reach[rt] = torch.sigmoid(logits).cpu().numpy()
        results["cascade_reach"] = reach

        # 3. Cascade path (edge activation scores)
        path_scores = {}
        for src_t, rel, dst_t in self.data.edge_types:
            if "sim_" in rel:
                continue
            if src_t not in h_dict or dst_t not in h_dict:
                continue
            ei = self.data[src_t, rel, dst_t].edge_index
            ea = None
            if hasattr(self.data[src_t, rel, dst_t], "edge_attr"):
                ea = self.data[src_t, rel, dst_t].edge_attr
            h_s = h_dict[src_t][ei[0]]
            h_d = h_dict[dst_t][ei[1]]
            scores = torch.sigmoid(self.model.path_head(h_s, h_d, ea))
            path_scores[(src_t, rel, dst_t)] = scores.cpu().numpy()
        results["cascade_path"] = path_scores

        # 4. Impact severity
        if "FinancialImpact" in h_dict:
            pred = self.model.severity_head(h_dict["FinancialImpact"])
            results["impact_severity"] = pred.cpu().numpy()

        # 5. Substitution embeddings
        if "Supplier" in h_dict:
            embeds = self.model.substitution_head(h_dict["Supplier"])
            results["substitution_embeddings"] = embeds.cpu().numpy()
            # Compute pairwise similarity
            sim = torch.mm(embeds, embeds.t())
            results["substitution_sim"] = sim.cpu().numpy()

        # Also store node embeddings for downstream use
        results["embeddings"] = {
            nt: h.cpu().numpy() for nt, h in h_dict.items()
        }

        return results


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Multiobjective R-GCN for SCM Cascading Disruption Prediction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cascade_gnn.py
  python cascade_gnn.py --graph augmented_graph/augmented_hetero_graph.pt
  python cascade_gnn.py --epochs 200 --lr 0.001 --hidden 128
  python cascade_gnn.py --eval-only --checkpoint gnn_outputs/best_model.pt

Pipeline sequence:
  relation.py → multilayerhin.py → build_node_features_scm.py
  → metapath_scm.py → build_augmented_hetero_scm.py → cascade_gnn.py
        """,
    )
    parser.add_argument("--graph", default="augmented_graph/augmented_hetero_graph.pt",
                        help="Path to augmented HeteroData .pt file")
    parser.add_argument("--hin-dir", default="hin_graph_out",
                        help="HIN output dir for label generation")
    parser.add_argument("--metapath-dir", default="metapath_out",
                        help="Metapath output dir for substitution labels")
    parser.add_argument("--edges-csv", default=None,
                        help="Path to hin_edges.csv (for cascade path labels)")
    parser.add_argument("--output", "-o", default="gnn_outputs",
                        help="Output directory")
    parser.add_argument("--hidden", type=int, default=128,
                        help="Hidden dimension (default: 128)")
    parser.add_argument("--heads", type=int, default=4,
                        help="GAT attention heads (default: 4)")
    parser.add_argument("--dropout", type=float, default=0.2,
                        help="Dropout rate (default: 0.2)")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Learning rate (default: 1e-3)")
    parser.add_argument("--weight-decay", type=float, default=1e-4,
                        help="Weight decay (default: 1e-4)")
    parser.add_argument("--epochs", type=int, default=150,
                        help="Training epochs (default: 150)")
    parser.add_argument("--patience", type=int, default=30,
                        help="Early stopping patience (default: 30)")
    parser.add_argument("--device", default="auto",
                        help="Device: auto, cpu, cuda")
    parser.add_argument("--eval-only", action="store_true",
                        help="Run evaluation only (requires --checkpoint)")
    parser.add_argument("--checkpoint", default=None,
                        help="Path to saved model checkpoint")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # ── Setup ─────────────────────────────────────────────────────────────
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("  CASCADE GNN  —  Multiobjective R-GCN Training")
    print("  Automobile Supply Chain Disruption Prediction")
    print("=" * 70)

    # ── Load graph ────────────────────────────────────────────────────────
    print(f"\n📦 Loading augmented HeteroData from {args.graph}...")
    data = torch.load(args.graph, weights_only=False)
    print(f"  Node types: {data.node_types}")
    print(f"  Edge types: {len(data.edge_types)} relation types")
    for nt in data.node_types:
        n = data[nt].num_nodes
        d = data[nt].x.shape[1] if hasattr(data[nt], "x") else 0
        print(f"    {nt:<20} nodes={n:<6} feat_dim={d}")

    # ── Verify / create train-val-test masks ─────────────────────────────
    print("\n" + "─" * 70)
    print("TRAIN / VAL / TEST SPLIT")
    print("─" * 70)

    has_masks = all(
        hasattr(data[nt], "train_mask") for nt in data.node_types
    )
    if has_masks:
        print("  ✓ Masks found in loaded graph (from build_augmented_hetero_scm.py)")
        for nt in data.node_types:
            n = data[nt].num_nodes
            tr = data[nt].train_mask.sum().item()
            va = data[nt].val_mask.sum().item()
            te = data[nt].test_mask.sum().item()
            print(f"    {nt:<20} train={tr:<4} val={va:<4} test={te:<4} "
                  f"(total={n})")
            # Sanity: if all masks are empty or all True, regenerate
            if tr + va + te == 0 or tr == n:
                has_masks = False
                print(f"    ⚠  {nt} masks are trivial — regenerating")
                break

    if not has_masks:
        print("  ⚠  Creating new 70/15/15 train/val/test split...")
        rng = torch.Generator().manual_seed(args.seed)
        for nt in data.node_types:
            n = data[nt].num_nodes
            perm = torch.randperm(n, generator=rng)
            n_train = int(0.70 * n)
            n_val   = int(0.15 * n)

            data[nt].train_mask = torch.zeros(n, dtype=torch.bool)
            data[nt].val_mask   = torch.zeros(n, dtype=torch.bool)
            data[nt].test_mask  = torch.zeros(n, dtype=torch.bool)

            data[nt].train_mask[perm[:n_train]] = True
            data[nt].val_mask[perm[n_train:n_train + n_val]] = True
            data[nt].test_mask[perm[n_train + n_val:]] = True

            print(f"    {nt:<20} train={data[nt].train_mask.sum():<4} "
                  f"val={data[nt].val_mask.sum():<4} "
                  f"test={data[nt].test_mask.sum():<4}")

    # ── Recalibrate edge confidence scores ───────────────────────────────
    print("\n" + "─" * 70)
    print("CONFIDENCE RECALIBRATION")
    print("─" * 70)
    print("  Gemini assigned near-uniform confidence (~0.95) to most edges.")
    print("  Recalibrating using graph structure: degree penalty + doc count.")

    # Step 1: Compute in-degree per node type (for degree-based penalty)
    in_degree = {}  # (node_type, node_idx) → total in-degree
    for src_t, rel, dst_t in data.edge_types:
        if "sim_" in rel:
            continue
        ei = data[src_t, rel, dst_t].edge_index
        for idx in range(ei.size(1)):
            d = int(ei[1, idx])
            key = (dst_t, d)
            in_degree[key] = in_degree.get(key, 0) + 1

    # Step 2: Find max count across all edges (for count normalisation)
    max_count = 1.0
    for src_t, rel, dst_t in data.edge_types:
        if "sim_" in rel:
            continue
        if hasattr(data[src_t, rel, dst_t], "edge_attr"):
            ea = data[src_t, rel, dst_t].edge_attr
            if ea.shape[1] >= 2:
                mc = ea[:, 1].max().item()
                max_count = max(max_count, mc)

    # Step 3: Recalibrate each edge type's confidence
    stats_before, stats_after = [], []
    for src_t, rel, dst_t in data.edge_types:
        if "sim_" in rel:
            continue
        if not hasattr(data[src_t, rel, dst_t], "edge_attr"):
            continue

        ea = data[src_t, rel, dst_t].edge_attr
        if ea.shape[1] < 2:
            continue

        conf_orig = ea[:, 0].clone()
        counts    = ea[:, 1]
        ei        = data[src_t, rel, dst_t].edge_index

        stats_before.append(conf_orig.mean().item())

        # Recalibrate: conf_new = conf × degree_penalty × count_boost
        #   degree_penalty = 1 / log2(2 + in_degree_of_target)
        #     → high-degree targets (hub OEMs) get penalised
        #   count_boost = (count / max_count)^0.3
        #     → edges seen in multiple docs get boosted (corroboration)
        #   Then rescale to [0.15, 0.95] for usable spread

        new_conf = conf_orig.clone()
        for idx in range(ei.size(1)):
            d = int(ei[1, idx])
            deg = in_degree.get((dst_t, d), 1)
            deg_penalty = 1.0 / np.log2(2.0 + deg)
            cnt_boost = (counts[idx].item() / max_count) ** 0.3
            new_conf[idx] = conf_orig[idx] * deg_penalty * cnt_boost

        # Rescale to [0.15, 0.95]
        if new_conf.numel() > 1:
            cmin, cmax = new_conf.min(), new_conf.max()
            if cmax > cmin:
                new_conf = 0.15 + 0.80 * (new_conf - cmin) / (cmax - cmin)

        ea[:, 0] = new_conf
        stats_after.append(new_conf.mean().item())

    if stats_before:
        print(f"  Before: mean={np.mean(stats_before):.3f}  "
              f"(range across edge types)")
        print(f"  After:  mean={np.mean(stats_after):.3f}  "
              f"(spread to [0.15, 0.95])")
        print(f"  Recalibrated {len(stats_before)} relation edge types")
    else:
        print("  ⚠  No edge attributes found to recalibrate")

    # ── Generate labels ───────────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("LABEL GENERATION")
    print("─" * 70)

    label_gen = LabelGenerator(data, args.hin_dir)
    labels = {
        "risk":          label_gen.generate_risk_labels(),
        "reach":         label_gen.generate_cascade_reach_labels(),
        "path":          label_gen.generate_cascade_path_labels(args.edges_csv),
        "severity":      label_gen.generate_severity_labels(),
        "substitution":  label_gen.generate_substitution_labels(args.metapath_dir),
    }

    # ── Build model ───────────────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("MODEL CONSTRUCTION")
    print("─" * 70)

    metadata = data.metadata()
    in_dims = {}
    for nt in data.node_types:
        if hasattr(data[nt], "x"):
            in_dims[nt] = data[nt].x.shape[1]
        else:
            in_dims[nt] = 1
            data[nt].x = torch.ones(data[nt].num_nodes, 1)

    num_oems = data["OEM"].num_nodes if "OEM" in data.node_types else 20

    # Detect edge_attr dim from RELATION edges (not sim edges which are 1-dim)
    edge_attr_dim = 7
    for s, r, d in data.edge_types:
        if "sim_" in r:
            continue  # sim edges have 1-dim attr, skip them
        if hasattr(data[s, r, d], "edge_attr"):
            dim = data[s, r, d].edge_attr.shape[1]
            if dim >= 5:  # relation edges have 5-7 dims
                edge_attr_dim = dim
                print(f"  Edge attr dim: {edge_attr_dim} "
                      f"(from {s}-[{r}]->{d})")
                break

    model = CascadeGNN(
        metadata      = metadata,
        in_dims       = in_dims,
        hidden_dim    = args.hidden,
        num_oems      = num_oems,
        edge_attr_dim = edge_attr_dim,
        num_heads     = args.heads,
        dropout       = args.dropout,
    )

    n_params = sum(p.numel() for p in model.parameters())
    n_train  = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters:     {n_params:,}")
    print(f"  Trainable parameters: {n_train:,}")
    print(f"  Hidden dimension:     {args.hidden}")
    print(f"  GAT heads:            {args.heads}")
    print(f"  Edge attr dim:        {edge_attr_dim}")

    # ── Load checkpoint if provided ───────────────────────────────────────
    if args.checkpoint:
        print(f"\n  Loading checkpoint: {args.checkpoint}")
        ckpt = torch.load(args.checkpoint, weights_only=False,
                          map_location="cpu")
                # Tolerant loading: if graph changed (new nodes/edges),
        # some param shapes may differ. Load what fits, random-init the rest.
        try:
            model.load_state_dict(ckpt["model_state_dict"])
            print("  ✓ Checkpoint loaded (exact match)")
        except RuntimeError as e:
            print(f"  ⚠  Strict load failed, trying partial load...")
            saved_state   = ckpt["model_state_dict"]
            current_state = model.state_dict()
            
            compatible = {}
            skipped    = []
            
            for key in saved_state:
                if key in current_state and saved_state[key].shape == current_state[key].shape:
                    compatible[key] = saved_state[key]
                else:
                    saved_shape = tuple(saved_state[key].shape) if key in saved_state else "missing"
                    cur_shape   = tuple(current_state[key].shape) if key in current_state else "missing"
                    skipped.append((key, saved_shape, cur_shape))
            
            if skipped:
                print(f"  Skipped {len(skipped)} params with shape mismatch:")
                for name, ss, cs in skipped[:10]:
                    print(f"    {name}: saved={ss} → current={cs}")
                if len(skipped) > 10:
                    print(f"    ... and {len(skipped) - 10} more")
            
            current_state.update(compatible)
            model.load_state_dict(current_state)
            print(f"  ✓ Loaded {len(compatible)}/{len(saved_state)} params, "
                  f"{len(skipped)} reinitialized")

    # ── Training ──────────────────────────────────────────────────────────
    trainer = Trainer(model, data, labels, lr=args.lr,
                      weight_decay=args.weight_decay, device=args.device)
    print(f"\n  Device: {trainer.device}")

    if args.eval_only:
        print("\n" + "─" * 70)
        print("EVALUATION ONLY")
        print("─" * 70)
        test_metrics = trainer.evaluate("test")
        for k, v in sorted(test_metrics.items()):
            print(f"  {k}: {v:.4f}")

        predictions = trainer.predict()
        _save_predictions(predictions, output_dir, data, args.hin_dir)
        print(f"\n✅ Predictions saved to {output_dir}")
        return

    print("\n" + "─" * 70)
    print(f"TRAINING  —  {args.epochs} epochs, patience={args.patience}")
    print("─" * 70)

    best_val_loss = float("inf")
    patience_counter = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        train_losses = trainer.train_epoch()
        val_metrics  = trainer.evaluate("val")

        val_total = val_metrics.get("val_total", float("inf"))
        improved  = val_total < best_val_loss

        if improved:
            best_val_loss = val_total
            patience_counter = 0
            # Save best model
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_loss": val_total,
                "train_losses": train_losses,
            }, output_dir / "best_model.pt")
        else:
            patience_counter += 1

        history.append({
            "epoch": epoch,
            "train": train_losses,
            "val": val_metrics,
        })

        if epoch % 10 == 0 or epoch == 1 or improved:
            w = train_losses.get("learned_weights", [0]*5)
            w_str = " ".join(f"{x:.2f}" for x in w)
            marker = " ★" if improved else ""
            print(
                f"  Epoch {epoch:>4} │ "
                f"train={train_losses['total']:.4f} │ "
                f"val={val_total:.4f} │ "
                f"risk={train_losses['risk_score']:.3f} "
                f"reach={train_losses['cascade_reach']:.3f} "
                f"path={train_losses['cascade_path']:.3f} "
                f"sev={train_losses['impact_severity']:.3f} "
                f"sub={train_losses['substitution']:.3f} │ "
                f"w=[{w_str}]{marker}"
            )

        if patience_counter >= args.patience:
            print(f"\n  Early stopping at epoch {epoch} "
                  f"(patience={args.patience})")
            break

    # ── Load best model and final evaluation ──────────────────────────────
    print("\n" + "─" * 70)
    print("FINAL EVALUATION (best model)")
    print("─" * 70)

    ckpt = torch.load(output_dir / "best_model.pt", weights_only=False,
                      map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    trainer = Trainer(model, data, labels, lr=args.lr, device=args.device)

    test_metrics = trainer.evaluate("test")
    for k, v in sorted(test_metrics.items()):
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")

    # ── Generate and save predictions ─────────────────────────────────────
    predictions = trainer.predict()
    _save_predictions(predictions, output_dir, data, args.hin_dir)

    # ── Save training history ─────────────────────────────────────────────
    with open(output_dir / "training_history.json", "w") as fh:
        json.dump(history, fh, indent=2, default=str)

    # ── Save final report ─────────────────────────────────────────────────
    report = {
        "best_epoch":    ckpt["epoch"],
        "best_val_loss": float(ckpt["val_loss"]),
        "test_metrics":  test_metrics,
        "model_config": {
            "hidden_dim": args.hidden,
            "num_heads":  args.heads,
            "dropout":    args.dropout,
            "lr":         args.lr,
            "epochs":     args.epochs,
        },
        "graph_stats": {
            "node_types": list(data.node_types),
            "edge_types": [f"{s}-[{r}]->{d}" for s, r, d in data.edge_types],
            "num_nodes":  {nt: int(data[nt].num_nodes) for nt in data.node_types},
        },
    }
    with open(output_dir / "training_report.json", "w") as fh:
        json.dump(report, fh, indent=2)

    print(f"\n✅ Training complete!")
    print(f"  Best model:      {output_dir / 'best_model.pt'}")
    print(f"  Predictions:     {output_dir / 'predictions/'}")
    print(f"  Training report: {output_dir / 'training_report.json'}")
    print(f"  Training history:{output_dir / 'training_history.json'}")


# ══════════════════════════════════════════════════════════════════════════════
#  PREDICTION SAVING
# ══════════════════════════════════════════════════════════════════════════════

def _save_predictions(predictions: dict, output_dir: Path, data: HeteroData,
                      hin_dir: str = "hin_graph_out"):
    """Save all 5 objective predictions to disk with detailed terminal output."""
    pred_dir = output_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    # ── Load node registry for name resolution ────────────────────────
    node_names = {}  # (type, local_idx) → entity name
    try:
        gids_path = Path(hin_dir) / "nodes" / "type_to_gids.json"
        reg_path  = Path(hin_dir) / "nodes" / "node_registry.json"
        if gids_path.exists() and reg_path.exists():
            with open(gids_path, encoding="utf-8") as fh:
                type_to_gids = json.load(fh)
            with open(reg_path, encoding="utf-8") as fh:
                registry = json.load(fh)
            for ntype, gids in type_to_gids.items():
                sorted_gids = sorted(int(g) for g in gids)
                for local_idx, gid in enumerate(sorted_gids):
                    info = registry.get(str(gid), {})
                    name = info.get("node_text", "") if isinstance(info, dict) else str(info)
                    if name:
                        node_names[(ntype, local_idx)] = name
    except Exception:
        pass  # name resolution is optional

    def get_name(ntype, idx):
        name = node_names.get((ntype, idx), "")
        return f" ({name})" if name else ""

    # ══════════════════════════════════════════════════════════════════
    print("\n" + "═" * 70)
    print("  PREDICTION RESULTS — ALL 5 OBJECTIVES")
    print("═" * 70)

    # ── 1. Risk Scores ────────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("  Objective 1: RISK SCORE (which suppliers/OEMs are exposed?)")
    print("─" * 70)
    for nt, scores in predictions.get("risk_scores", {}).items():
        np.save(pred_dir / f"risk_scores_{nt}.npy", scores)
        top_k = min(10, len(scores))
        top_idx = np.argsort(scores)[-top_k:][::-1]
        bot_idx = np.argsort(scores)[:min(5, len(scores))]
        print(f"\n  Top-{top_k} riskiest {nt} nodes:")
        for rank, idx in enumerate(top_idx):
            print(f"    {rank+1:>2}. node_{idx:<4} risk={scores[idx]:.3f}"
                  f"{get_name(nt, idx)}")
        print(f"\n  Lowest-risk {nt} nodes:")
        for rank, idx in enumerate(bot_idx):
            print(f"    {rank+1:>2}. node_{idx:<4} risk={scores[idx]:.3f}"
                  f"{get_name(nt, idx)}")
        print(f"\n  {nt} distribution: min={scores.min():.3f} "
              f"mean={scores.mean():.3f} max={scores.max():.3f} "
              f"std={scores.std():.3f}")

    # ── 2. Cascade Reach ──────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("  Objective 2: CASCADE REACH (if trigger fires, who gets hit?)")
    print("─" * 70)
    for rt, reach in predictions.get("cascade_reach", {}).items():
        np.save(pred_dir / f"cascade_reach_{rt}.npy", reach)
        n_triggers, n_oems = reach.shape
        # Show top-3 most impactful triggers
        trigger_impact = reach.sum(axis=1)  # total OEM disruption per trigger
        top_triggers = np.argsort(trigger_impact)[-3:][::-1]
        print(f"\n  {rt}: {n_triggers} triggers → {n_oems} OEMs")
        print(f"  Top-3 most impactful {rt} triggers:")
        for rank, ti in enumerate(top_triggers):
            affected_oems = np.where(reach[ti] > 0.1)[0]
            top_oem = np.argmax(reach[ti])
            print(f"    {rank+1}. trigger_{ti}{get_name(rt, ti)}: "
                  f"affects {len(affected_oems)} OEMs, "
                  f"strongest → OEM node_{top_oem} ({reach[ti, top_oem]:.3f})"
                  f"{get_name('OEM', top_oem)}")

    # ── 3. Cascade Path ───────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("  Objective 3: CASCADE PATH (which edges carry the disruption?)")
    print("─" * 70)
    path_summary = {}
    top_activated = []
    for key, scores in predictions.get("cascade_path", {}).items():
        s, r, d = key
        fname = f"path_scores_{s}__{r}__{d}.npy"
        np.save(pred_dir / fname, scores)
        mean_s = float(np.mean(scores))
        act_pct = float((scores > 0.5).mean() * 100)
        path_summary[f"{s}-[{r}]->{d}"] = {
            "mean_score": mean_s, "activated_pct": act_pct,
        }
        top_activated.append((act_pct, mean_s, f"{s}-[{r}]->{d}", len(scores)))
    with open(pred_dir / "path_summary.json", "w") as fh:
        json.dump(path_summary, fh, indent=2)

    # Show top-10 most activated edge types
    top_activated.sort(reverse=True)
    print(f"\n  Top-10 most cascade-active edge types:")
    for rank, (pct, mean, name, ne) in enumerate(top_activated[:10]):
        print(f"    {rank+1:>2}. {name}: {pct:.1f}% activated "
              f"(mean={mean:.3f}, {ne} edges)")
    # Show least activated
    bot = [x for x in top_activated if x[0] < 50]
    if bot:
        bot.sort()
        print(f"\n  Least-activated edge types ({len(bot)} below 50%):")
        for pct, mean, name, ne in bot[:5]:
            print(f"      {name}: {pct:.1f}% activated ({ne} edges)")

    # ── 4. Impact Severity ────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("  Objective 4: IMPACT SEVERITY (how bad is the financial damage?)")
    print("─" * 70)
    if "impact_severity" in predictions:
        sev = predictions["impact_severity"]
        np.save(pred_dir / "impact_severity.npy", sev)
        top_k = min(10, len(sev))
        top_idx = np.argsort(sev)[-top_k:][::-1]
        print(f"\n  Top-{top_k} highest predicted severity (FinancialImpact nodes):")
        for rank, idx in enumerate(top_idx):
            print(f"    {rank+1:>2}. node_{idx:<4} severity={sev[idx]:.3f}"
                  f"{get_name('FinancialImpact', idx)}")
        print(f"\n  Severity distribution: min={sev.min():.3f} "
              f"mean={sev.mean():.3f} max={sev.max():.3f} "
              f"std={sev.std():.3f}")
    else:
        print("  ⚠  No severity predictions generated")

    # ── 5. Supplier Substitution ──────────────────────────────────────
    print("\n" + "─" * 70)
    print("  Objective 5: SUBSTITUTION (who can replace this supplier?)")
    print("─" * 70)
    if "substitution_sim" in predictions:
        sim = predictions["substitution_sim"]
        np.save(pred_dir / "substitution_similarity.npy", sim)
        np.save(pred_dir / "substitution_embeddings.npy",
                predictions["substitution_embeddings"])

        # Show top-5 suppliers with their best substitutes
        n_sup = sim.shape[0]
        # Pick 5 high-risk suppliers (if risk scores available)
        if "risk_scores" in predictions and "Supplier" in predictions["risk_scores"]:
            risk_s = predictions["risk_scores"]["Supplier"]
            showcase_idx = np.argsort(risk_s)[-5:][::-1]
        else:
            showcase_idx = list(range(min(5, n_sup)))

        print(f"\n  Substitution pairs for top-risk suppliers:")
        for si in showcase_idx:
            row = sim[si].copy()
            row[si] = -1  # exclude self
            top3 = np.argsort(row)[-3:][::-1]
            subs = ", ".join(
                f"node_{j} ({row[j]:.2f}){get_name('Supplier', j)}"
                for j in top3
            )
            print(f"    Supplier node_{si}{get_name('Supplier', si)}:")
            print(f"      Best substitutes → {subs}")
    else:
        print("  ⚠  No substitution predictions generated")

    # ── 6. Save all node embeddings ───────────────────────────────────
    embed_dir = pred_dir / "embeddings"
    embed_dir.mkdir(exist_ok=True)
    for nt, emb in predictions.get("embeddings", {}).items():
        np.save(embed_dir / f"embed_{nt}.npy", emb)

    print(f"\n" + "═" * 70)
    print(f"  All predictions saved to {pred_dir}")
    print(f"  Node embeddings saved to {embed_dir}")
    print(f"═" * 70)


if __name__ == "__main__":
    main()