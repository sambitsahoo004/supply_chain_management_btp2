import json
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from scipy.sparse import load_npz, csr_matrix

try:
    import torch
    from torch_geometric.data import HeteroData
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("❌ PyTorch Geometric not available — cannot build HeteroData")
    exit(1)
    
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

LAYER_ORDER = ["L1_Physical", "L2_Geographic", "L3_Risk", "L4_Financial"]
LAYER_IDX   = {L: i for i, L in enumerate(LAYER_ORDER)}

ALL_ENTITY_TYPES: List[str] = [
    "Supplier", "OEM", "Component", "RawMaterial",
    "Region", "Facility", "LogisticsNode",
    "RiskEvent", "PolicyEvent", "BankruptcyEvent",
    "FinancialImpact",
]

# Entity types that have a causal similarity file
CAUSAL_SOURCE_TYPES = {"RiskEvent", "PolicyEvent", "BankruptcyEvent", "Region"}


# ══════════════════════════════════════════════════════════════════════════════
#  AUGMENTED HETERODATA BUILDER
# ══════════════════════════════════════════════════════════════════════════════

class SCMAugmentedHeteroBuilder:
    """
    Assembles the final PyG HeteroData for GNN training on the SCM HIN.

    Reads three output directories:
      hin_dir       — multilayerhin.py's hin_graph_out/
      features_dir  — build_node_features_scm.py's node_features_scm/
      metapath_dir  — metapath_scm.py's metapath_out/
    """

    def __init__(self, hin_dir: str, features_dir: str,
                 metapath_dir: str, output_dir: str):
        self.hin_dir      = Path(hin_dir)
        self.features_dir = Path(features_dir)
        self.metapath_dir = Path(metapath_dir)
        self.output_dir   = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Load node registry (type_to_gids gives ordered global IDs per type)
        self.type_to_gids: Dict[str, List[int]] = {}
        self._load_node_registry()

        self.data = HeteroData()

    # ── helpers ──────────────────────────────────────────────────────────────

    def _load_json(self, path: Path) -> dict:
        if not path.exists():
            print(f"  ⚠  Not found: {path}")
            return {}
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    def _load_node_registry(self):
        raw = self._load_json(
            self.hin_dir / "nodes" / "type_to_gids.json")
        for etype, gids in raw.items():
            self.type_to_gids[etype] = sorted(int(g) for g in gids)
        print(f"  ✓ Node registry: "
              f"{sum(len(v) for v in self.type_to_gids.values())} nodes "
              f"across {len(self.type_to_gids)} types")

    def get_entity_types(self) -> List[str]:
        available = set(self.type_to_gids.keys())
        return [t for t in ALL_ENTITY_TYPES if t in available]

    def _sparse_to_edge_index(self, mat: csr_matrix
                               ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convert a scipy sparse matrix to PyG (edge_index, edge_weight)."""
        coo         = mat.tocoo()
        edge_index  = torch.tensor(
            np.stack([coo.row, coo.col]), dtype=torch.long)
        edge_weight = torch.tensor(
            coo.data.astype(np.float32), dtype=torch.float)
        return edge_index, edge_weight

    def _keep_topk_per_row(self, mat: csr_matrix, k: int) -> csr_matrix:
        """Retain only top-k entries per row (for dense similarity matrices)."""
        rows, cols, data = [], [], []
        for i in range(mat.shape[0]):
            s, e = mat.indptr[i], mat.indptr[i + 1]
            if e - s == 0:
                continue
            rd, rc = mat.data[s:e], mat.indices[s:e]
            if len(rd) > k:
                top_idx = np.argpartition(rd, -k)[-k:]
                rd, rc  = rd[top_idx], rc[top_idx]
            rows.extend([i] * len(rd))
            cols.extend(rc.tolist())
            data.extend(rd.tolist())
        return csr_matrix((data, (rows, cols)), shape=mat.shape)

    # ── STEP 1: Node features ─────────────────────────────────────────────────

    def load_node_features(self):
        """
        Load pre-computed feature matrices from build_node_features_scm.py.
        Falls back to placeholder ones tensor if file is absent.
        """
        print("\n" + "─" * 60)
        print("STEP 1 — Loading node features")
        print("─" * 60)

        for etype in self.get_entity_types():
            n        = len(self.type_to_gids[etype])
            feat_file = self.features_dir / f"features_{etype}.npy"

            if feat_file.exists():
                x = torch.from_numpy(np.load(feat_file)).float()
                print(f"  ✓ {etype:<20} {tuple(x.shape)}")
            else:
                print(f"  ⚠  {etype:<20} features missing — using zeros")
                x = torch.zeros((n, 1), dtype=torch.float)

            self.data[etype].x         = x
            self.data[etype].num_nodes = n

    # ── STEP 2: Original relation edges ───────────────────────────────────────

    def load_original_edges(self):
        """
        Load every relation adjacency matrix produced by multilayerhin.py.

        Adjacency filename convention:
            hin_graph_out/relations/<SrcType>__<RELATION>__<DstType>.npz

        Edge attribute tensor (7-wide):
          [confidence, count, is_cycle, needs_degree_norm, is_reverse,
           is_cross_layer, layer_combo_idx]

        FIX: The adjacency .npz is a sparse matrix where duplicate (src, dst)
        pairs were already aggregated (mean confidence).  The _meta.npz stores
        the per-edge arrays (rows, cols, weights, counts, is_cycle, etc.) that
        are guaranteed to match 1:1.  We build edge_index FROM the meta.npz
        rows/cols to ensure consistent dimensions.  If meta.npz is missing,
        we fall back to COO extraction from the adjacency matrix.
        """
        print("\n" + "─" * 60)
        print("STEP 2 — Loading original relation edges")
        print("─" * 60)

        rel_dir = self.hin_dir / "relations"
        if not rel_dir.exists():
            print(f"  ⚠  Relations dir not found: {rel_dir}")
            return

        loaded = 0
        for npz_file in sorted(rel_dir.glob("*.npz")):
            if "_meta" in npz_file.stem:
                continue                           # skip metadata files

            parts = npz_file.stem.split("__")
            if len(parts) != 3:
                continue

            src_type, relation, dst_type = parts

            # Only include types that are in our schema
            if src_type not in LAYER_MAP or dst_type not in LAYER_MAP:
                continue

            # ── Try meta.npz first (guaranteed consistent arrays) ────────
            meta_file = rel_dir / f"{npz_file.stem}_meta.npz"
            if meta_file.exists():
                try:
                    meta_npz = np.load(meta_file, allow_pickle=True)
                    rows     = meta_npz["rows"].astype(np.int64)
                    cols     = meta_npz["cols"].astype(np.int64)
                    weights  = meta_npz["weights"].astype(np.float32)
                    counts   = meta_npz["counts"].astype(np.float32)
                    is_cycle = meta_npz["is_cycle"].astype(np.float32)
                    nd_norm  = meta_npz["needs_degree_norm"].astype(np.float32)
                    is_rev   = meta_npz["is_reverse"].astype(np.float32)

                    if len(rows) == 0:
                        continue

                    edge_index = torch.tensor(
                        np.stack([rows, cols]), dtype=torch.long)
                    ne = len(rows)
                except Exception:
                    # Fall through to adjacency-based loading
                    meta_file = None

            if not meta_file or not meta_file.exists():
                # ── Fallback: load from adjacency matrix COO ─────────────
                try:
                    adj = load_npz(npz_file)
                except Exception as exc:
                    print(f"  ⚠  Failed to load {npz_file.name}: {exc}")
                    continue

                edge_index, edge_weight = self._sparse_to_edge_index(adj)
                if edge_index.size(1) == 0:
                    continue

                ne      = edge_index.size(1)
                weights = edge_weight.numpy()
                counts  = np.ones(ne, dtype=np.float32)
                is_cycle = nd_norm = is_rev = np.zeros(ne, dtype=np.float32)

            # ── Build 7-dim edge attribute tensor ────────────────────────
            src_layer = LAYER_MAP.get(src_type, "")
            dst_layer = LAYER_MAP.get(dst_type, "")
            is_cross  = float(src_layer != dst_layer)

            # Layer combo index: encode as (src_layer_idx * 4 + dst_layer_idx)
            sl_idx    = LAYER_IDX.get(src_layer, 0)
            dl_idx    = LAYER_IDX.get(dst_layer, 0)
            combo_idx = float(sl_idx * len(LAYER_ORDER) + dl_idx)

            edge_attr = torch.tensor(
                np.stack([
                    weights,
                    counts,
                    is_cycle,
                    nd_norm,
                    is_rev,
                    np.full(ne, is_cross,  dtype=np.float32),
                    np.full(ne, combo_idx, dtype=np.float32),
                ], axis=1),
                dtype=torch.float,
            )

            self.data[src_type, relation, dst_type].edge_index = edge_index
            self.data[src_type, relation, dst_type].edge_attr  = edge_attr
            loaded += 1
            print(f"  ✓ {src_type}-[{relation}]->{dst_type}  "
                  f"({edge_index.size(1)} edges, cross={bool(is_cross)})")

        print(f"\n  Total relation types loaded: {loaded}")

    # ── STEP 3: Symmetric meta-path edges (PathSim) ───────────────────────────

    def add_symmetric_metapath_edges(self,
                                     threshold: float = 0.1,
                                     top_k:     int   = 50):
        """
        For each entity type, load combined_similarity_sym.npz and add:
            (EntityType, 'sim_sym', EntityType)
        These encode substitution / clustering relationships.
        """
        print("\n" + "─" * 60)
        print(f"STEP 3 — Symmetric meta-path edges  "
              f"(threshold={threshold}, top_k={top_k})")
        print("─" * 60)

        for etype in self.get_entity_types():
            self._add_metapath_edge_type(
                etype, "combined_similarity_sym.npz", "sim_sym",
                threshold, top_k)

    # ── STEP 4: Causal meta-path edges (DirectionalSim) ──────────────────────

    def add_causal_metapath_edges(self,
                                  threshold: float = 0.05,
                                  top_k:     int   = 30):
        """
        For causal source types (RiskEvent, PolicyEvent, BankruptcyEvent,
        Region), scan individual DirectionalSim files and add:
            (EntityType, 'sim_causal', EntityType)
        These encode risk propagation and policy exposure pathways.

        FIX: metapath_scm.py does NOT produce combined_similarity_causal.npz.
        It saves individual files: similarities_directional/CAU1_directional.npz,
        CAU2_directional.npz, etc.  We aggregate them here.

        IMPORTANT: DirectionalSim matrices are RECTANGULAR (e.g., RiskEvent ×
        FinancialImpact). For adding as same-type edges we only use matrices
        where both dimensions match (square), OR we skip non-square ones
        (they represent cross-type causal flows which are already captured
        by the original HIN edges in Step 2).
        """
        print("\n" + "─" * 60)
        print(f"STEP 4 — Causal meta-path edges  "
              f"(threshold={threshold}, top_k={top_k})")
        print("─" * 60)

        for etype in self.get_entity_types():
            if etype not in CAUSAL_SOURCE_TYPES:
                continue

            n = len(self.type_to_gids.get(etype, []))
            if n == 0:
                continue

            causal_dir = self.metapath_dir / etype / "similarities_directional"
            if not causal_dir.exists():
                print(f"  ⚠  No directional dir for {etype}")
                continue

            # Scan all individual directional files and aggregate
            # Only use square matrices (same-type causal similarity)
            dir_files = sorted(causal_dir.glob("*_directional.npz"))
            if not dir_files:
                continue

            # Aggregate: element-wise max across all causal path matrices
            aggregated = None
            paths_used = 0

            for f in dir_files:
                try:
                    S = load_npz(f).tocsr()
                except Exception:
                    continue

                # Only use square matrices where both dims match n
                # (same-type causal similarity, e.g., RiskEvent × RiskEvent)
                if S.shape[0] != n or S.shape[1] != n:
                    continue

                paths_used += 1
                if aggregated is None:
                    aggregated = S.copy()
                else:
                    # Element-wise max: take the stronger causal signal
                    aggregated = aggregated.maximum(S)

            if aggregated is None or paths_used == 0:
                print(f"  ⚠  No square causal matrices for {etype} "
                      f"(all are cross-type rectangles — OK)")
                continue

            # Apply threshold and top-k filtering
            aggregated = aggregated.tocsr()
            aggregated.data[aggregated.data < threshold] = 0
            aggregated.eliminate_zeros()
            aggregated = self._keep_topk_per_row(aggregated, top_k)

            edge_index, edge_weight = self._sparse_to_edge_index(aggregated)
            if edge_index.size(1) == 0:
                continue

            self.data[etype, "sim_causal", etype].edge_index = edge_index
            self.data[etype, "sim_causal", etype].edge_attr = edge_weight.unsqueeze(1)
            print(f"  ✓ {etype}-[sim_causal]->{etype}  "
                  f"({edge_index.size(1)} edges from {paths_used} paths)")

    def _add_metapath_edge_type(self, etype: str, filename: str,
                                 rel_name: str, threshold: float, top_k: int):
        """Shared loader for both symmetric and causal similarity files."""
        sim_file = self.metapath_dir / etype / filename
        if not sim_file.exists():
            return

        try:
            S = load_npz(sim_file).tocsr()
        except Exception as exc:
            print(f"  ⚠  {etype} / {filename}: {exc}")
            return

        # Filter by threshold
        S.data[S.data < threshold] = 0
        S.eliminate_zeros()

        # Keep top-k per row (controls graph density)
        S = self._keep_topk_per_row(S, top_k)

        edge_index, edge_weight = self._sparse_to_edge_index(S)
        if edge_index.size(1) == 0:
            return

        self.data[etype, rel_name, etype].edge_index = edge_index
        self.data[etype, rel_name, etype].edge_attr  = edge_weight.unsqueeze(1)
        print(f"  ✓ {etype}-[{rel_name}]->{etype}  "
              f"({edge_index.size(1)} edges)")

    # ── STEP 5: Metapath weights as graph-level attribute ─────────────────────

    def attach_metapath_weights(self):
        """
        Load metapath_weights.json for each entity type and store as a
        graph-level attribute on HeteroData.  Mirrors CTI approach but
        handles both sym_weights and causal_weights dicts from metapath_scm.py.
        """
        print("\n" + "─" * 60)
        print("STEP 5 — Attaching meta-path weights")
        print("─" * 60)

        weights_dict = {}
        for etype in self.get_entity_types():
            w_file = self.metapath_dir / etype / "metapath_weights.json"
            if not w_file.exists():
                continue
            with open(w_file, encoding="utf-8") as fh:
                w = json.load(fh)
            weights_dict[etype] = w
            n_sym    = len(w.get("similarity_paths", {}))
            n_causal = len(w.get("causal_paths",     {}))
            print(f"  ✓ {etype:<20} sym={n_sym}  causal={n_causal}")

        # HeteroData supports arbitrary graph-level attributes
        self.data.metapath_weights = weights_dict

    # ── STEP 7: Training masks ────────────────────────────────────────────────

    def add_training_masks(self,
                           train_ratio: float = 0.7,
                           val_ratio:   float = 0.15,
                           seed:        int   = 42):
        """
        Add train / val / test boolean masks for every entity type.

        SCM DIFFERENCE: CTI masked only IOC types; here we mask all 11 types
        so multi-task GNNs can be trained end-to-end across layers.
        Masks are generated per-type with a fixed random seed for reproducibility.
        """
        print("\n" + "─" * 60)
        print("STEP 7 — Adding training masks")
        print("─" * 60)

        rng = np.random.default_rng(seed)
        for etype in self.get_entity_types():
            n     = len(self.type_to_gids[etype])
            order = rng.permutation(n)

            n_train = int(n * train_ratio)
            n_val   = int(n * val_ratio)

            train_mask = torch.zeros(n, dtype=torch.bool)
            val_mask   = torch.zeros(n, dtype=torch.bool)
            test_mask  = torch.zeros(n, dtype=torch.bool)

            train_mask[order[:n_train]]                  = True
            val_mask  [order[n_train: n_train + n_val]]  = True
            test_mask [order[n_train + n_val:]]          = True

            self.data[etype].train_mask = train_mask
            self.data[etype].val_mask   = val_mask
            self.data[etype].test_mask  = test_mask

            print(f"  ✓ {etype:<20}  "
                  f"train={train_mask.sum()}  "
                  f"val={val_mask.sum()}  "
                  f"test={test_mask.sum()}")

    # ── STEP 8: Validate ─────────────────────────────────────────────────────

    def _validate(self):
        """Basic sanity checks before saving."""
        print("\n" + "─" * 60)
        print("STEP 8 — Validation")
        print("─" * 60)
        ok = True
        for etype in self.get_entity_types():
            n = self.data[etype].num_nodes
            if not hasattr(self.data[etype], "x"):
                print(f"  ✗ {etype} missing node features")
                ok = False
                continue
            if self.data[etype].x.shape[0] != n:
                print(f"  ✗ {etype} feature row mismatch "
                      f"({self.data[etype].x.shape[0]} vs {n})")
                ok = False
            else:
                print(f"  ✓ {etype:<20}  "
                      f"nodes={n}  feat_dim={self.data[etype].x.shape[1]}")

        for etype_triple in self.data.edge_types:
            src, rel, dst = etype_triple
            ei = self.data[etype_triple].edge_index
            if ei.shape[0] != 2:
                print(f"  ✗ Edge index shape error: {src}-{rel}->{dst}")
                ok = False

        if ok:
            print("\n  ✅ All checks passed")
        else:
            print("\n  ⚠  Some checks failed — review output above")
        return ok

    # ── Main pipeline ─────────────────────────────────────────────────────────

    def build(self,
              add_sym_metapath:    bool  = True,
              add_causal_metapath: bool  = True,
              sym_threshold:       float = 0.1,
              causal_threshold:    float = 0.05,
              top_k_sym:           int   = 50,
              top_k_causal:        int   = 30,
              add_masks:           bool  = True,
              train_ratio:         float = 0.7,
              val_ratio:           float = 0.15,
              seed:                int   = 42) -> HeteroData:
        print("\n" + "═" * 70)
        print("  SCM AUGMENTED HETERODATA BUILDER — Automobile Supply Chain")
        print("═" * 70)

        self.load_node_features()                           # Step 1
        self.load_original_edges()                          # Step 2

        if add_sym_metapath:
            self.add_symmetric_metapath_edges(              # Step 3
                threshold=sym_threshold, top_k=top_k_sym)

        if add_causal_metapath:
            self.add_causal_metapath_edges(                 # Step 4
                threshold=causal_threshold, top_k=top_k_causal)

        self.attach_metapath_weights()                      # Step 5
        # Step 6 — layer-bridge flags are baked into edge_attr in Step 2

        if add_masks:
            self.add_training_masks(                        # Step 7
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                seed=seed)

        self._validate()                                    # Step 8
        self._print_summary()
        return self.data

    def _print_summary(self):
        print("\n" + "═" * 70)
        print("  HETERODATA SUMMARY")
        print("═" * 70)

        print(f"\n  Node types ({len(self.data.node_types)}):")
        for nt in self.data.node_types:
            n    = self.data[nt].num_nodes
            fdim = self.data[nt].x.shape[1] if hasattr(self.data[nt], "x") else 0
            layer= LAYER_MAP.get(nt, "?")
            print(f"    {nt:<22} nodes={n:<5} feat={fdim:<5} [{layer}]")

        print(f"\n  Edge types ({len(self.data.edge_types)}):")
        for src, rel, dst in self.data.edge_types:
            ne   = self.data[src, rel, dst].edge_index.size(1)
            eadim= (self.data[src, rel, dst].edge_attr.shape[1]
                    if hasattr(self.data[src, rel, dst], "edge_attr") else 0)
            print(f"    {src}-[{rel}]->{dst}  "
                  f"edges={ne}  attr_dim={eadim}")

        mb = self._estimate_memory_mb()
        print(f"\n  Estimated memory: {mb:.2f} MB")

    def _estimate_memory_mb(self) -> float:
        b = 0
        for nt in self.data.node_types:
            if hasattr(self.data[nt], "x"):
                b += self.data[nt].x.nelement() * self.data[nt].x.element_size()
        for et in self.data.edge_types:
            ei = self.data[et].edge_index
            b += ei.nelement() * ei.element_size()
            if hasattr(self.data[et], "edge_attr"):
                ea = self.data[et].edge_attr
                b += ea.nelement() * ea.element_size()
        return b / 1024 / 1024

    # ── Save ─────────────────────────────────────────────────────────────────

    def save(self, filename: str = "augmented_hetero_graph.pt"):
        out_pt   = self.output_dir / filename
        out_json = self.output_dir / "heterodata_meta.json"

        torch.save(self.data, out_pt)
        print(f"\n  💾 HeteroData → {out_pt}")

        meta = {
            "node_types": list(self.data.node_types),
            "edge_types": [
                f"{s}-[{r}]->{d}" for s, r, d in self.data.edge_types
            ],
            "num_nodes": {
                nt: int(self.data[nt].num_nodes)
                for nt in self.data.node_types
            },
            "feature_dims": {
                nt: int(self.data[nt].x.shape[1])
                for nt in self.data.node_types
                if hasattr(self.data[nt], "x")
            },
            "num_edges": {
                f"{s}-[{r}]->{d}": int(self.data[s,r,d].edge_index.size(1))
                for s, r, d in self.data.edge_types
            },
            "edge_attr_dim": {
                f"{s}-[{r}]->{d}": int(self.data[s,r,d].edge_attr.shape[1])
                for s, r, d in self.data.edge_types
                if hasattr(self.data[s,r,d], "edge_attr")
            },
            "has_metapath_weights": hasattr(self.data, "metapath_weights"),
            "has_training_masks":   any(
                hasattr(self.data[nt], "train_mask")
                for nt in self.data.node_types),
            "layer_map": LAYER_MAP,
        }
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)
        print(f"  💾 Metadata   → {out_json}")


# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Build augmented HeteroData for SCM GNN training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full build (all meta-path edge types)
  python build_augmented_hetero_scm.py

  # Skip causal edges (faster, only PathSim similarity)
  python build_augmented_hetero_scm.py --no-causal

  # Custom paths
  python build_augmented_hetero_scm.py \\
    --hin-dir     hin_graph_out \\
    --features-dir node_features_scm \\
    --metapath-dir metapath_out \\
    --output      augmented_graph

Pipeline sequence:
  relation.py  →  multilayerhin.py  →  build_node_features_scm.py
  metapath_scm.py  →  build_augmented_hetero_scm.py  →  GNN training

Output:
  augmented_graph/
  ├── augmented_hetero_graph.pt   ← main file for GNN training
  └── heterodata_meta.json
        """,
    )
    parser.add_argument("--hin-dir",      "-i", default="hin_graph_out",
                        help="Multilayer HIN dir (default: hin_graph_out)")
    parser.add_argument("--features-dir", "-f", default="node_features_scm",
                        help="Node features dir (default: node_features_scm)")
    parser.add_argument("--metapath-dir", "-m", default="metapath_out",
                        help="Meta-path output dir (default: metapath_out)")
    parser.add_argument("--output",       "-o", default="augmented_graph",
                        help="Output dir (default: augmented_graph)")
    parser.add_argument("--no-sym-metapath", action="store_true",
                        help="Skip symmetric (PathSim) meta-path edges")
    parser.add_argument("--no-causal", action="store_true",
                        help="Skip causal (DirectionalSim) meta-path edges")
    parser.add_argument("--sym-threshold",   type=float, default=0.1,
                        help="Similarity threshold for sym edges (default: 0.1)")
    parser.add_argument("--causal-threshold",type=float, default=0.05,
                        help="Similarity threshold for causal edges (default: 0.05)")
    parser.add_argument("--top-k-sym",    type=int, default=50,
                        help="Top-K per node for sym edges (default: 50)")
    parser.add_argument("--top-k-causal", type=int, default=30,
                        help="Top-K per node for causal edges (default: 30)")
    parser.add_argument("--no-masks", action="store_true",
                        help="Skip train/val/test mask generation")
    parser.add_argument("--train-ratio",  type=float, default=0.7)
    parser.add_argument("--val-ratio",    type=float, default=0.15)
    parser.add_argument("--seed",         type=int,   default=42)
    parser.add_argument("--output-file",  default="augmented_hetero_graph.pt",
                        help="Output filename (default: augmented_hetero_graph.pt)")
    args = parser.parse_args()

    builder = SCMAugmentedHeteroBuilder(
        hin_dir      = args.hin_dir,
        features_dir = args.features_dir,
        metapath_dir = args.metapath_dir,
        output_dir   = args.output,
    )

    builder.build(
        add_sym_metapath    = not args.no_sym_metapath,
        add_causal_metapath = not args.no_causal,
        sym_threshold       = args.sym_threshold,
        causal_threshold    = args.causal_threshold,
        top_k_sym           = args.top_k_sym,
        top_k_causal        = args.top_k_causal,
        add_masks           = not args.no_masks,
        train_ratio         = args.train_ratio,
        val_ratio           = args.val_ratio,
        seed                = args.seed,
    )

    builder.save(args.output_file)
    print("\n✅ Augmented HeteroData build complete!")
    print("\nNext steps:")
    print("  1. python train_gnn_scm.py "
          "--graph augmented_graph/augmented_hetero_graph.pt")
    print("  2. python compute_embeddings_scm.py")
    print("  3. python analyze_risk_scm.py")


if __name__ == "__main__":
    main()