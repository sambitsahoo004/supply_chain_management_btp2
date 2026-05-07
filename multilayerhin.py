import csv
import json
import argparse
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set
from collections import defaultdict
import numpy as np
from scipy.sparse import csr_matrix, save_npz

# ── Optional imports ──────────────────────────────────────────────────────────
try:
    import networkx as nx
    NETWORKX_AVAILABLE = True
except ImportError:
    NETWORKX_AVAILABLE = False
    print("⚠  NetworkX not available — graph export disabled")

try:
    import torch
    from torch_geometric.data import HeteroData
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("⚠  PyTorch Geometric not available — HeteroData export disabled")


# ══════════════════════════════════════════════════════════════════════════════
#  SCHEMA  —  mirrored from relation.py so the builder is self-contained
# ══════════════════════════════════════════════════════════════════════════════

LAYER_MAP: Dict[str, str] = {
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

LAYER_NAMES: Dict[str, str] = {
    "L1_Physical":    "Physical Supply Chain",
    "L2_Geographic":  "Geographic & Infrastructure",
    "L3_Risk":        "Risk",
    "L4_Financial":   "Financial",
}

ENTITY_TYPES: Set[str] = set(LAYER_MAP.keys())

# Relations that are feedback / cycle relations (flagged in relation.py)
CYCLE_RELATIONS: Set[str] = {
    "LEADS_TO_BANKRUPTCY",
    "CAUSES",
    "TRIGGERS",
}

# Relations whose reversal creates high fan-in at the target
HIGH_FANIN_RELATIONS: Set[str] = {
    "OCCURS_IN", "ENACTED_IN", "TRIGGERED_IN",
    "LOCATED_IN", "OPERATES_IN", "EXTRACTED_IN",
}

# Semantic-inverse pairs — no extra rev_ is added for these
SEMANTIC_INVERSE_PAIRS: List[frozenset] = [
    frozenset({"OWNS",        "OWNED_BY"}),
    frozenset({"PRODUCES",    "PRODUCED_AT"}),
    frozenset({"PRODUCES_AT", "PRODUCED_AT"}),
]
_ALREADY_BIDIRECTIONAL: Set[str] = {
    r for pair in SEMANTIC_INVERSE_PAIRS for r in pair
}

# Cross-layer bridge combinations for downstream analytics
LAYER_BRIDGE_COMBOS: Set[str] = {
    "L1-L2", "L1-L3", "L1-L4",
    "L2-L1", "L2-L3", "L2-L4",
    "L3-L1", "L3-L2", "L3-L4",
    "L4-L1", "L4-L2", "L4-L3",
    "within-L1", "within-L2", "within-L3", "within-L4",
}


# ══════════════════════════════════════════════════════════════════════════════
#  NODE  REGISTRY
# ══════════════════════════════════════════════════════════════════════════════

class NodeRegistry:
    """
    Ingests hin_nodes.csv (produced by relation.py) and provides fast
    lookup by (type, text) → local-index-within-type and global-node-id.
    """

    def __init__(self):
        # canonical key  "NodeType::node_text_lowercase"  → global int id
        self._key_to_gid:    Dict[str, int]  = {}
        # global id → full attribute dict (from CSV row)
        self.gid_to_node:    Dict[int, dict] = {}
        # node_type → ordered list of global ids  (sorted ascending)
        self.type_to_gids:   Dict[str, List[int]] = defaultdict(list)
        # pre-built local index maps (type → {gid: local_pos})
        self._local_maps:    Dict[str, Dict[int, int]] = {}
        self._counter = 0

    # ── Loading ──────────────────────────────────────────────────────────────
    def load_from_csv(self, nodes_csv: Path) -> None:
        """Load nodes from hin_nodes.csv produced by relation.py."""
        if not nodes_csv.exists():
            raise FileNotFoundError(f"Nodes CSV not found: {nodes_csv}")

        print(f"  Loading nodes from {nodes_csv} …")
        with open(nodes_csv, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            # ── relation.py writes "type" and "text"; normalise both column
            #    name conventions so either CSV works ──────────────────────
            for row in reader:
                node_type = (row.get("type") or row.get("node_type") or "").strip()
                node_text = (row.get("text") or row.get("node_text") or "").strip()
                if not node_type or not node_text:
                    continue
                if node_type not in ENTITY_TYPES:
                    continue           # skip any entity type outside our schema
                self._register(node_type, node_text, row)

        # Build stable local-position maps (sorted by gid for determinism)
        for ntype, gids in self.type_to_gids.items():
            gids.sort()
            self._local_maps[ntype] = {gid: idx for idx, gid in enumerate(gids)}

        print(f"  ✓ {self._counter} nodes registered across "
              f"{len(self.type_to_gids)} types")

    def _register(self, node_type: str, node_text: str, row: dict) -> int:
        key = f"{node_type}::{node_text.lower().strip()}"
        if key in self._key_to_gid:
            return self._key_to_gid[key]
        gid = self._counter
        self._counter += 1
        self._key_to_gid[key] = gid
        node_row = dict(row)
        node_row["_gid"]        = gid
        node_row["node_type"]   = node_type   # normalised — always present
        node_row["node_text"]   = node_text   # normalised — always present
        node_row["type"]        = node_type   # original relation.py column name
        node_row["text"]        = node_text   # original relation.py column name
        node_row["layer"]       = LAYER_MAP.get(node_type, "unknown")
        self.gid_to_node[gid]   = node_row
        self.type_to_gids[node_type].append(gid)
        return gid

    # ── Lookup ───────────────────────────────────────────────────────────────
    def get_gid(self, node_type: str, node_text: str) -> Optional[int]:
        key = f"{node_type}::{node_text.lower().strip()}"
        return self._key_to_gid.get(key)

    def local_pos(self, node_type: str, gid: int) -> Optional[int]:
        return self._local_maps.get(node_type, {}).get(gid)

    def type_size(self, node_type: str) -> int:
        return len(self.type_to_gids.get(node_type, []))

    # ── Statistics ───────────────────────────────────────────────────────────
    def statistics(self) -> dict:
        return {
            "total_nodes": self._counter,
            "by_type": {t: len(ids) for t, ids in self.type_to_gids.items()},
            "by_layer": self._count_by_layer(),
        }

    def _count_by_layer(self) -> dict:
        counts: Dict[str, int] = defaultdict(int)
        for ntype, gids in self.type_to_gids.items():
            layer = LAYER_MAP.get(ntype, "unknown")
            counts[layer] += len(gids)
        return dict(counts)


# ══════════════════════════════════════════════════════════════════════════════
#  EDGE  REGISTRY
# ══════════════════════════════════════════════════════════════════════════════

class EdgeRegistry:
    """
    Ingests hin_edges.csv (produced by relation.py) and aggregates edges
    per (src_type, relation, dst_type) triplet.
    """

    def __init__(self, node_registry: NodeRegistry):
        self._nr = node_registry
        # triplet key → list of (src_gid, dst_gid, confidence, is_cycle,
        #                         needs_degree_norm, is_reverse, doc_id,
        #                         layer_bridge)
        self.edges: Dict[Tuple, List[tuple]] = defaultdict(list)
        self._loaded  = 0
        self._skipped = 0

    # ── Loading ──────────────────────────────────────────────────────────────
    def load_from_csv(self, edges_csv: Path) -> None:
        if not edges_csv.exists():
            raise FileNotFoundError(f"Edges CSV not found: {edges_csv}")

        print(f"  Loading edges from {edges_csv} …")
        with open(edges_csv, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                src_type = row.get("source_type", "").strip()
                src_text = row.get("source_text", "").strip()
                relation = row.get("relation",    "").strip()
                dst_type = row.get("target_type", "").strip()
                dst_text = row.get("target_text", "").strip()

                if not (src_type and src_text and relation and dst_type and dst_text):
                    self._skipped += 1
                    continue

                src_gid = self._nr.get_gid(src_type, src_text)
                dst_gid = self._nr.get_gid(dst_type, dst_text)

                if src_gid is None or dst_gid is None:
                    self._skipped += 1
                    continue

                try:
                    confidence = float(row.get("confidence", 0.8) or 0.8)
                except (ValueError, TypeError):
                    confidence = 0.8

                is_cycle          = str(row.get("is_cycle",          "False")).lower() == "true"
                needs_degree_norm = str(row.get("needs_degree_norm", "False")).lower() == "true"
                is_reverse        = str(row.get("is_reverse",        "False")).lower() == "true"
                layer_bridge      = row.get("layer_bridge", "").strip()
                doc_id            = row.get("doc_id", "").strip()

                key = (src_type, relation, dst_type)
                self.edges[key].append((
                    src_gid, dst_gid, confidence,
                    is_cycle, needs_degree_norm, is_reverse,
                    doc_id, layer_bridge,
                ))
                self._loaded += 1

        print(f"  ✓ {self._loaded} edges loaded, {self._skipped} skipped")

    # ── Adjacency matrix builder ──────────────────────────────────────────────
    def build_adjacency_matrices(self) -> Dict[Tuple, dict]:
        """
        Build one sparse CSR adjacency matrix per (src_type, relation, dst_type).
        Returns a dict keyed by that triplet.
        """
        print("\nBuilding adjacency matrices …")
        matrices: Dict[Tuple, dict] = {}

        for key, edge_list in self.edges.items():
            src_type, relation, dst_type = key

            n_src = self._nr.type_size(src_type)
            n_dst = self._nr.type_size(dst_type)
            if n_src == 0 or n_dst == 0:
                continue

            # Aggregate duplicate (src, dst) pairs → mean confidence
            agg: Dict[Tuple[int,int], dict] = defaultdict(
                lambda: {"weights": [], "cycle": False,
                         "degree_norm": False, "reverse": False,
                         "doc_ids": [], "layer_bridges": []}
            )
            for src_gid, dst_gid, conf, cyc, dnorm, rev, doc_id, lb in edge_list:
                lp_src = self._nr.local_pos(src_type, src_gid)
                lp_dst = self._nr.local_pos(dst_type, dst_gid)
                if lp_src is None or lp_dst is None:
                    continue
                k2 = (lp_src, lp_dst)
                agg[k2]["weights"].append(conf)
                agg[k2]["cycle"]        |= cyc
                agg[k2]["degree_norm"]  |= dnorm
                agg[k2]["reverse"]      |= rev
                if doc_id:
                    agg[k2]["doc_ids"].append(doc_id)
                if lb:
                    agg[k2]["layer_bridges"].append(lb)

            if not agg:
                continue

            rows, cols      = [], []
            weights         = []
            counts          = []
            is_cycle_arr    = []
            needs_norm_arr  = []
            is_rev_arr      = []

            for (r, c), info in agg.items():
                rows.append(r);  cols.append(c)
                weights.append(float(np.mean(info["weights"])))
                counts.append(len(info["weights"]))
                is_cycle_arr.append(int(info["cycle"]))
                needs_norm_arr.append(int(info["degree_norm"]))
                is_rev_arr.append(int(info["reverse"]))

            adj = csr_matrix(
                (weights, (rows, cols)),
                shape=(n_src, n_dst), dtype=np.float32,
            )

            # Determine predominant layer_bridge for this relation type
            all_bridges = [
                lb
                for _, _, _, _, _, _, _, lb in edge_list
                if lb
            ]
            dominant_bridge = (
                max(set(all_bridges), key=all_bridges.count)
                if all_bridges else ""
            )

            # Is this a within-layer or cross-layer relation?
            src_layer = LAYER_MAP.get(src_type, "")
            dst_layer = LAYER_MAP.get(dst_type, "")
            cross_layer = src_layer != dst_layer

            matrices[key] = {
                "adjacency":        adj,
                "rows":             np.array(rows,          dtype=np.int32),
                "cols":             np.array(cols,          dtype=np.int32),
                "weights":          np.array(weights,       dtype=np.float32),
                "counts":           np.array(counts,        dtype=np.int32),
                "is_cycle":         np.array(is_cycle_arr,  dtype=np.int8),
                "needs_degree_norm":np.array(needs_norm_arr,dtype=np.int8),
                "is_reverse":       np.array(is_rev_arr,    dtype=np.int8),
                "src_type":         src_type,
                "dst_type":         dst_type,
                "relation":         relation,
                "src_layer":        src_layer,
                "dst_layer":        dst_layer,
                "cross_layer":      cross_layer,
                "dominant_bridge":  dominant_bridge,
                "shape":            (n_src, n_dst),
                "num_edges":        len(rows),
                "density":          len(rows) / (n_src * n_dst) if n_src * n_dst > 0 else 0.0,
            }
            print(f"    {src_type:18s} --[{relation:30s}]--> {dst_type:18s} "
                  f": {len(rows):>6} edges  "
                  f"{'[cross-layer]' if cross_layer else ''}")

        print(f"  ✓ {len(matrices)} relation types built")
        return matrices

    def statistics(self) -> dict:
        stats = {}
        for (src_type, relation, dst_type), edges in self.edges.items():
            confs = [e[2] for e in edges]
            key_str = f"{src_type}__{relation}__{dst_type}"
            stats[key_str] = {
                "count":           len(edges),
                "avg_confidence":  float(np.mean(confs)) if confs else 0.0,
                "cycle_edges":     sum(1 for e in edges if e[3]),
                "reverse_edges":   sum(1 for e in edges if e[5]),
                "cross_layer":     LAYER_MAP.get(src_type) != LAYER_MAP.get(dst_type),
            }
        return stats


# ══════════════════════════════════════════════════════════════════════════════
#  MULTILAYER  HIN  BUILDER
# ══════════════════════════════════════════════════════════════════════════════

class MultilayerHINBuilder:
    """
    Orchestrates the full build pipeline:
        CSV inputs  →  NodeRegistry + EdgeRegistry
                    →  Adjacency matrices
                    →  NetworkX MultiDiGraph + per-layer subgraphs
                    →  PyTorch Geometric HeteroData
                    →  Saved artefacts + report
    """

    def __init__(self, output_dir: str = "hin_graph_out"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "relations").mkdir(exist_ok=True)
        (self.output_dir / "nodes").mkdir(exist_ok=True)
        (self.output_dir / "layers").mkdir(exist_ok=True)

        self.node_registry = NodeRegistry()
        self.edge_registry: Optional[EdgeRegistry] = None

    # ── I/O helpers ──────────────────────────────────────────────────────────
    def _load_inputs(self, nodes_csv: Path, edges_csv: Path) -> None:
        print("\n" + "─" * 60)
        print("STEP 1 — Loading node and edge CSVs")
        print("─" * 60)
        self.node_registry.load_from_csv(nodes_csv)
        self.edge_registry = EdgeRegistry(self.node_registry)
        self.edge_registry.load_from_csv(edges_csv)

    # ── Adjacency matrix persistence ─────────────────────────────────────────
    def _save_matrices(self, matrices: Dict[Tuple, dict]) -> None:
        print("\n" + "─" * 60)
        print("STEP 3 — Saving adjacency matrices")
        print("─" * 60)
        rel_dir = self.output_dir / "relations"
        relation_meta = {}

        for key, data in matrices.items():
            src_type, relation, dst_type = key
            safe_name = relation.replace(" ", "_")
            base = f"{src_type}__{safe_name}__{dst_type}"

            adj_file  = rel_dir / f"{base}.npz"
            meta_file = rel_dir / f"{base}_meta.npz"

            save_npz(str(adj_file), data["adjacency"])
            np.savez(
                str(meta_file),
                rows             = data["rows"],
                cols             = data["cols"],
                weights          = data["weights"],
                counts           = data["counts"],
                is_cycle         = data["is_cycle"],
                needs_degree_norm= data["needs_degree_norm"],
                is_reverse       = data["is_reverse"],
            )
            print(f"  ✓ {base}  ({data['num_edges']} edges)")

            relation_meta[f"{src_type}__{relation}__{dst_type}"] = {
                "src_type":        src_type,
                "relation":        relation,
                "dst_type":        dst_type,
                "src_layer":       data["src_layer"],
                "dst_layer":       data["dst_layer"],
                "cross_layer":     data["cross_layer"],
                "dominant_bridge": data["dominant_bridge"],
                "num_edges":       data["num_edges"],
                "shape":           list(data["shape"]),
                "density":         data["density"],
                "adj_file":        str(adj_file.name),
                "meta_file":       str(meta_file.name),
            }

        meta_out = rel_dir / "relation_catalogue.json"
        with open(meta_out, "w", encoding="utf-8") as fh:
            json.dump(relation_meta, fh, indent=2, ensure_ascii=False)
        print(f"\n  ✓ Relation catalogue → {meta_out.name}")

    # ── Node registry persistence ─────────────────────────────────────────────
    def _save_node_registry(self) -> None:
        print("\n" + "─" * 60)
        print("STEP 4 — Saving node registry")
        print("─" * 60)
        nodes_dir = self.output_dir / "nodes"

        # Full registry  (gid → node dict)
        registry_out = nodes_dir / "node_registry.json"
        serializable = {
            str(gid): {k: v for k, v in node.items() if isinstance(v, (str, int, float, bool, type(None)))}
            for gid, node in self.node_registry.gid_to_node.items()
        }
        with open(registry_out, "w", encoding="utf-8") as fh:
            json.dump(serializable, fh, indent=2, ensure_ascii=False)
        print(f"  ✓ node_registry.json  ({len(serializable)} nodes)")

        # Type → gids mapping
        type_map_out = nodes_dir / "type_to_gids.json"
        with open(type_map_out, "w", encoding="utf-8") as fh:
            json.dump(
                {t: ids for t, ids in self.node_registry.type_to_gids.items()},
                fh, indent=2,
            )
        print(f"  ✓ type_to_gids.json")

        # Local index map  (type → {gid: local_pos})  — needed to reload HeteroData
        local_map_out = nodes_dir / "local_index_map.json"
        local_maps_serializable = {
            t: {str(gid): pos for gid, pos in lmap.items()}
            for t, lmap in self.node_registry._local_maps.items()
        }
        with open(local_map_out, "w", encoding="utf-8") as fh:
            json.dump(local_maps_serializable, fh, indent=2)
        print(f"  ✓ local_index_map.json")

        # Per-layer node lists
        layer_dir = self.output_dir / "layers"
        layers: Dict[str, list] = defaultdict(list)
        for gid, node in self.node_registry.gid_to_node.items():
            layer = LAYER_MAP.get(node["node_type"], "unknown")
            layers[layer].append({
                "gid":       gid,
                "node_type": node["node_type"],
                "node_text": node["node_text"],
            })
        for layer_key, node_list in layers.items():
            layer_file = layer_dir / f"{layer_key}.json"
            with open(layer_file, "w", encoding="utf-8") as fh:
                json.dump(node_list, fh, indent=2, ensure_ascii=False)
            print(f"  ✓ {layer_file.name}  ({len(node_list)} nodes)")

    # ── NetworkX graph ────────────────────────────────────────────────────────
    def _build_networkx(self, matrices: Dict[Tuple, dict]):
        if not NETWORKX_AVAILABLE:
            return None

        print("\n" + "─" * 60)
        print("STEP 5 — Building NetworkX MultiDiGraph")
        print("─" * 60)

        G = nx.MultiDiGraph()

        # Add all nodes with attributes
        for gid, node in self.node_registry.gid_to_node.items():
            G.add_node(
                gid,
                node_type  = node["node_type"],
                node_text  = node["node_text"],
                layer      = LAYER_MAP.get(node["node_type"], "unknown"),
            )

        # Add edges for every relation type
        for (src_type, relation, dst_type), data in matrices.items():
            src_gids = self.node_registry.type_to_gids.get(src_type, [])
            dst_gids = self.node_registry.type_to_gids.get(dst_type, [])
            for i, (lp_src, lp_dst) in enumerate(zip(data["rows"], data["cols"])):
                if lp_src >= len(src_gids) or lp_dst >= len(dst_gids):
                    continue
                G.add_edge(
                    src_gids[lp_src],
                    dst_gids[lp_dst],
                    relation         = relation,
                    src_type         = src_type,
                    dst_type         = dst_type,
                    weight           = float(data["weights"][i]),
                    count            = int(data["counts"][i]),
                    is_cycle         = bool(data["is_cycle"][i]),
                    needs_degree_norm= bool(data["needs_degree_norm"][i]),
                    is_reverse       = bool(data["is_reverse"][i]),
                    src_layer        = data["src_layer"],
                    dst_layer        = data["dst_layer"],
                    cross_layer      = data["cross_layer"],
                )

        print(f"  ✓ Full graph: {G.number_of_nodes()} nodes, "
              f"{G.number_of_edges()} edges")

        # Save full graph
        full_graph_file = self.output_dir / "graph_multidigraph.gpickle"
        with open(full_graph_file, "wb") as fh:
            pickle.dump(G, fh, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  ✓ Saved {full_graph_file.name}")

        # Build and save per-layer subgraphs
        self._build_layer_subgraphs(G)

        return G

    def _build_layer_subgraphs(self, G) -> None:
        """Extract and persist one NetworkX subgraph per layer."""
        layer_subgraphs = {}
        for layer_key, layer_label in LAYER_NAMES.items():
            layer_nodes = [
                n for n, d in G.nodes(data=True)
                if d.get("layer") == layer_key
            ]
            # Include cross-layer edges that touch this layer on either side
            sub = G.subgraph(layer_nodes).copy()
            layer_subgraphs[layer_key] = sub
            print(f"    Layer {layer_label}: "
                  f"{sub.number_of_nodes()} nodes, {sub.number_of_edges()} edges")

        subgraph_file = self.output_dir / "layer_subgraphs.pkl"
        with open(subgraph_file, "wb") as fh:
            pickle.dump(layer_subgraphs, fh, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  ✓ Saved {subgraph_file.name}")

    # ── PyTorch Geometric HeteroData ──────────────────────────────────────────
    def _build_pytorch_heterodata(self, matrices: Dict[Tuple, dict]):
        if not TORCH_AVAILABLE:
            return None

        print("\n" + "─" * 60)
        print("STEP 6 — Building PyTorch Geometric HeteroData")
        print("─" * 60)

        data = HeteroData()

        # ── Node features ─────────────────────────────────────────────────────
        # Feature vector per node type: [degree_placeholder]
        # (replace with richer embeddings from build_node_features.py)
        for node_type, gids in self.node_registry.type_to_gids.items():
            n = len(gids)
            # Placeholder: ones — will be replaced by feature extractor
            data[node_type].x = torch.ones((n, 1), dtype=torch.float)
            data[node_type].num_nodes = n

        # ── Edge index & attributes ───────────────────────────────────────────
        for (src_type, relation, dst_type), mat in matrices.items():
            rows_l = mat["rows"].astype(np.int64)
            cols_l = mat["cols"].astype(np.int64)

            if len(rows_l) == 0:
                continue

            edge_index = torch.tensor([rows_l, cols_l], dtype=torch.long)

            # Edge attribute tensor: [confidence, count, is_cycle,
            #                         needs_degree_norm, is_reverse]
            edge_attr = torch.tensor(
                np.stack([
                    mat["weights"].astype(np.float32),
                    mat["counts"].astype(np.float32),
                    mat["is_cycle"].astype(np.float32),
                    mat["needs_degree_norm"].astype(np.float32),
                    mat["is_reverse"].astype(np.float32),
                ], axis=1),
                dtype=torch.float,
            )

            data[src_type, relation, dst_type].edge_index = edge_index
            data[src_type, relation, dst_type].edge_attr  = edge_attr

        print(f"  ✓ Node types  : {list(data.node_types)}")
        print(f"  ✓ Edge types  : {len(list(data.edge_types))}")
        print(f"  ✓ Total nodes : {data.num_nodes}")
        print(f"  ✓ Total edges : {data.num_edges}")

        hetero_file = self.output_dir / "hetero_graph.pt"
        torch.save(data, hetero_file)
        print(f"  ✓ Saved {hetero_file.name}")

        return data

    # ── Summary report ────────────────────────────────────────────────────────
    def _generate_report(
        self,
        matrices: Dict[Tuple, dict],
    ) -> None:
        print("\n" + "═" * 65)
        print("MULTILAYER HIN BUILD SUMMARY")
        print("═" * 65)

        node_stats = self.node_registry.statistics()
        edge_stats = self.edge_registry.statistics()

        total_edges = sum(s["count"] for s in edge_stats.values())
        cross_edges = sum(s["count"] for s in edge_stats.values() if s["cross_layer"])
        cycle_edges = sum(s["cycle_edges"] for s in edge_stats.values())
        rev_edges   = sum(s["reverse_edges"] for s in edge_stats.values())

        print(f"\nNodes : {node_stats['total_nodes']}")
        for layer_key, count in sorted(node_stats["by_layer"].items()):
            print(f"  {LAYER_NAMES.get(layer_key, layer_key):35s}: {count:6d}")
        print("\n  By type:")
        for ntype, count in sorted(node_stats["by_type"].items()):
            layer = LAYER_MAP.get(ntype, "?")
            print(f"    {ntype:20s} ({layer:15s}): {count:6d}")

        print(f"\nEdges : {total_edges}")
        print(f"  Cross-layer bridges : {cross_edges}")
        print(f"  Cycle-tagged        : {cycle_edges}")
        print(f"  Reverse edges       : {rev_edges}")

        print("\nRelation types:")
        for rel_key, stats in sorted(edge_stats.items(), key=lambda x: x[1]["count"], reverse=True):
            bridge = "⇄ cross" if stats["cross_layer"] else "⟳ within"
            print(f"  {rel_key:55s} {stats['count']:6d}  "
                  f"[conf={stats['avg_confidence']:.2f} {bridge}]")

        report = {
            "node_statistics":  node_stats,
            "edge_statistics":  edge_stats,
            "summary": {
                "total_nodes":     node_stats["total_nodes"],
                "total_edges":     total_edges,
                "cross_edges":     cross_edges,
                "cycle_edges":     cycle_edges,
                "reverse_edges":   rev_edges,
                "relation_types":  len(matrices),
                "entity_types":    len(node_stats["by_type"]),
                "layers":          list(LAYER_NAMES.keys()),
            },
        }

        report_file = self.output_dir / "multilayer_hin_report.json"
        with open(report_file, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
        print(f"\n✓ Report saved → {report_file.name}")
        print("═" * 65)

    # ── Main pipeline ─────────────────────────────────────────────────────────
    def build(
        self,
        nodes_csv:      str = "hin_output/hin_nodes.csv",
        edges_csv:      str = "hin_output/hin_edges.csv",
        build_networkx: bool = True,
        build_pytorch:  bool = True,
    ) -> None:
        print("=" * 65)
        print("  MULTILAYER HIN BUILDER  —  Automobile Supply Chain")
        print("=" * 65)

        # Step 1 — Load
        self._load_inputs(Path(nodes_csv), Path(edges_csv))

        # Step 2 — Build matrices
        print("\n" + "─" * 60)
        print("STEP 2 — Building adjacency matrices per relation type")
        print("─" * 60)
        matrices = self.edge_registry.build_adjacency_matrices()

        # Step 3 — Persist matrices
        self._save_matrices(matrices)

        # Step 4 — Persist node registry
        self._save_node_registry()

        # Step 5 — NetworkX
        if build_networkx:
            self._build_networkx(matrices)

        # Step 6 — PyG HeteroData
        if build_pytorch:
            self._build_pytorch_heterodata(matrices)

        # Step 7 — Report
        self._generate_report(matrices)

        print(f"\n✓ All outputs saved to: {self.output_dir.absolute()}")


# ══════════════════════════════════════════════════════════════════════════════
#  UTILITIES  —  post-build helpers
# ══════════════════════════════════════════════════════════════════════════════

def load_hetero_graph(output_dir: str = "hin_graph_out") -> "HeteroData":
    """Reload the saved HeteroData object for downstream GNN training."""
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch Geometric required to load hetero_graph.pt")
    path = Path(output_dir) / "hetero_graph.pt"
    return torch.load(str(path), weights_only=False)


def load_networkx_graph(output_dir: str = "hin_graph_out"):
    """Reload the full NetworkX MultiDiGraph."""
    path = Path(output_dir) / "graph_multidigraph.gpickle"
    with open(path, "rb") as fh:
        return pickle.load(fh)


def load_layer_subgraphs(output_dir: str = "hin_graph_out") -> dict:
    """Reload per-layer NetworkX subgraphs."""
    path = Path(output_dir) / "layer_subgraphs.pkl"
    with open(path, "rb") as fh:
        return pickle.load(fh)


def get_cross_layer_edges(G, src_layer: str, dst_layer: str) -> list:
    """
    Return all edges crossing from src_layer to dst_layer in a
    NetworkX MultiDiGraph G.

    Example:
        bridges = get_cross_layer_edges(G, "L3_Risk", "L4_Financial")
    """
    return [
        (u, v, k, d)
        for u, v, k, d in G.edges(keys=True, data=True)
        if d.get("src_layer") == src_layer and d.get("dst_layer") == dst_layer
    ]


# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Build Multilayer HIN for Automobile Supply Chain",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Build from default hin_output/ CSVs
  python build_multilayer_hin.py

  # Custom input/output paths
  python build_multilayer_hin.py \\
      --nodes hin_output/hin_nodes.csv \\
      --edges hin_output/hin_edges.csv \\
      --output hin_graph_out

  # Skip optional backends
  python build_multilayer_hin.py --no-networkx --no-pytorch

Output tree:
  hin_graph_out/
  ├── relations/          # per-relation .npz adjacency + metadata + catalogue
  ├── nodes/              # node_registry.json, type_to_gids.json, local_index_map.json
  ├── layers/             # L1_Physical.json  L2_Geographic.json  …
  ├── graph_multidigraph.gpickle
  ├── layer_subgraphs.pkl
  ├── hetero_graph.pt
  └── multilayer_hin_report.json
        """,
    )
    parser.add_argument("--nodes",       default="hin_output/hin_nodes.csv",
                        help="Path to hin_nodes.csv (default: hin_output/hin_nodes.csv)")
    parser.add_argument("--edges",       default="hin_output/hin_edges.csv",
                        help="Path to hin_edges.csv (default: hin_output/hin_edges.csv)")
    parser.add_argument("--output",  "-o", default="hin_graph_out",
                        help="Output directory (default: hin_graph_out)")
    parser.add_argument("--no-networkx", action="store_true",
                        help="Skip NetworkX graph generation")
    parser.add_argument("--no-pytorch",  action="store_true",
                        help="Skip PyTorch Geometric HeteroData generation")
    args = parser.parse_args()

    builder = MultilayerHINBuilder(output_dir=args.output)
    builder.build(
        nodes_csv      = args.nodes,
        edges_csv      = args.edges,
        build_networkx = not args.no_networkx,
        build_pytorch  = not args.no_pytorch,
    )
    print("\n✓ Multilayer HIN build complete!")


if __name__ == "__main__":
    main()