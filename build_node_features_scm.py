import json
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
from scipy.sparse import load_npz, csr_matrix

# ── optional heavy deps ───────────────────────────────────────────────────────
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from transformers import AutoTokenizer, AutoModel
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("⚠  Transformers not available — using fallback text features")

try:
    from tqdm import tqdm
    def _tqdm(it, **kw): return tqdm(it, **kw)
except ImportError:
    def _tqdm(it, **kw): return it


# ══════════════════════════════════════════════════════════════════════════════
#  SCM SCHEMA  (mirrors multilayerhin.py / metapath_scm.py)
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

LAYER_ORDER = ["L1_Physical", "L2_Geographic", "L3_Risk", "L4_Financial"]

ALL_ENTITY_TYPES: List[str] = [
    # L1
    "Supplier", "OEM", "Component", "RawMaterial",
    # L2
    "Region", "Facility", "LogisticsNode",
    # L3
    "RiskEvent", "PolicyEvent", "BankruptcyEvent",
    # L4
    "FinancialImpact",
]

# Entity types that have causal similarity files from metapath_scm.py
CAUSAL_SOURCE_TYPES = {"RiskEvent", "PolicyEvent", "BankruptcyEvent", "Region"}

# Entity types that only have symmetric similarity files
SIMILARITY_ONLY_TYPES = {
    "FinancialImpact", "Component", "RawMaterial", "Facility", "LogisticsNode"
}

# ── Domain-specific categorical lookups ───────────────────────────────────────
TIER_KEYWORDS   = {"tier-1": 0, "tier-2": 1, "tier-3": 2}
RISK_KEYWORDS   = {"strike": 0, "flood": 1, "earthquake": 2, "sanction": 3,
                   "cyberattack": 4, "fire": 5, "shortage": 6, "pandemic": 7}
POLICY_KEYWORDS = {"tariff": 0, "export ban": 1, "ev mandate": 2,
                   "subsidy": 3, "regulation": 4}


# ══════════════════════════════════════════════════════════════════════════════
#  NODE FEATURE BUILDER
# ══════════════════════════════════════════════════════════════════════════════

class SCMNodeFeatureBuilder:
    """
    Builds per-node-type feature matrices for the 4-layer SCM HIN.

    Feature components (stacked horizontally, then z-score normalised):
      1. Semantic  — transformer [CLS] embedding  OR  fallback (freq + one-hot)
      2. Structural — in/out/total degree + cross-layer degree breakdown
                      + approximate PageRank from metapath similarity
      3. Meta-path — mean/max/std/count from BOTH sym and causal similarity
                      files (causal block is zeros for non-source types)
      4. Layer     — 4-dim one-hot [L1, L2, L3, L4]
      5. Domain    — entity-type-specific signals (tier level, risk class, etc.)
    """

    def __init__(self, hin_dir: str, metapath_dir: str, output_dir: str):
        self.hin_dir      = Path(hin_dir)
        self.metapath_dir = Path(metapath_dir)
        self.output_dir   = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Load node registry produced by multilayerhin.py
        self.node_registry    = self._load_json(
            self.hin_dir / "nodes" / "node_registry.json")
        self.type_to_gids_raw = self._load_json(
            self.hin_dir / "nodes" / "type_to_gids.json")
        self.local_index_map  = self._load_json(
            self.hin_dir / "nodes" / "local_index_map.json")

        # Build reverse: gid (str) → node dict — for fast attribute access
        self._gid_to_node: Dict[str, dict] = {
            str(gid): ndict
            for gid, ndict in self.node_registry.items()
        } if isinstance(self.node_registry, dict) else {}

        # Tokenizer / model
        self.tokenizer = None
        self.model     = None
        if TRANSFORMERS_AVAILABLE:
            self._init_transformer()

    # ── helpers ──────────────────────────────────────────────────────────────

    def _load_json(self, path: Path) -> dict:
        if not path.exists():
            print(f"  ⚠  Not found: {path}")
            return {}
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    def _init_transformer(self, model_name: str = "microsoft/deberta-v3-small"):
        print(f"  🤖 Loading transformer: {model_name}")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model     = AutoModel.from_pretrained(model_name)
            self.model.eval()
            if TORCH_AVAILABLE and torch.cuda.is_available():
                self.model = self.model.cuda()
                print("     ✓ GPU")
            print("     ✓ Model ready")
        except Exception as exc:
            print(f"     ✗ {exc} — falling back")
            self.tokenizer = self.model = None

    def get_entity_types(self) -> List[str]:
        """Return entity types present in this HIN (intersection with schema)."""
        available = set(self.type_to_gids_raw.keys())
        return [t for t in ALL_ENTITY_TYPES if t in available]

    def get_ordered_gids(self, entity_type: str) -> List[int]:
        """
        Return local-index-ordered list of global node IDs for an entity type.
        Mirrors the ordering baked into adjacency matrices.
        """
        gids = self.type_to_gids_raw.get(entity_type, [])
        return sorted(int(g) for g in gids)

    def _node_attr(self, gid: int, key: str, default=None):
        return self._gid_to_node.get(str(gid), {}).get(key, default)

    # ── FEATURE 1: Semantic (transformer or fallback) ─────────────────────────

    def build_transformer_features(self, entity_type: str,
                                   batch_size: int = 32) -> np.ndarray:
        """
        Encode canonical node text with a transformer.
        Returns (N, embed_dim) float32 array.
        """
        if not (TRANSFORMERS_AVAILABLE and self.model is not None):
            return self._build_fallback_text_features(entity_type)

        print(f"  🔤 Transformer features — {entity_type}")
        gids  = self.get_ordered_gids(entity_type)
        if not gids:
            return np.array([])

        # Build text strings.  For SCM we prefix with entity type and any
        # domain context (tier level for Supplier, etc.) to improve embedding.
        texts = []
        for gid in gids:
            node_text = self._node_attr(gid, "text") or self._node_attr(gid, "node_text") or f"node_{gid}"
            # Prefix with type context for better domain separation
            prefix = self._domain_prefix(entity_type, gid, node_text)
            texts.append(f"{prefix}: {node_text}")

        device     = "cuda" if (TORCH_AVAILABLE and torch.cuda.is_available()) else "cpu"
        embeddings = []
        with torch.no_grad():
            for i in _tqdm(range(0, len(texts), batch_size),
                           desc=f"    Encoding {entity_type}"):
                batch = texts[i: i + batch_size]
                inputs = self.tokenizer(
                    batch, padding=True, truncation=True,
                    max_length=128, return_tensors="pt"
                ).to(device)
                out = self.model(**inputs)
                # [CLS] token
                embeddings.append(out.last_hidden_state[:, 0, :].cpu().numpy())

        result = np.vstack(embeddings).astype(np.float32)
        print(f"     ✓ {result.shape}")
        return result

    def _domain_prefix(self, entity_type: str, gid: int, text: str) -> str:
        """Construct a context prefix to steer the encoder."""
        if entity_type == "Supplier":
            tier = self._node_attr(gid, "tier_level") or ""
            return f"Supply chain {tier} supplier"
        if entity_type == "OEM":
            return "Automobile OEM manufacturer"
        if entity_type == "Component":
            return "Automotive component"
        if entity_type == "RawMaterial":
            return "Raw material supply chain"
        if entity_type == "RiskEvent":
            return "Supply chain risk disruption event"
        if entity_type == "PolicyEvent":
            return "Government regulatory policy event"
        if entity_type == "BankruptcyEvent":
            return "Supplier bankruptcy insolvency event"
        if entity_type == "FinancialImpact":
            return "Financial consequence monetary impact"
        if entity_type == "Region":
            return "Geographic region supply chain"
        if entity_type == "Facility":
            return "Manufacturing facility plant"
        if entity_type == "LogisticsNode":
            return "Logistics hub port transport node"
        return entity_type

    def _build_fallback_text_features(self, entity_type: str) -> np.ndarray:
        """
        Fallback when no transformer is available.
        Returns (N, 3 + 11) = (N, 14):
          [text_len, log_text_len, word_count, type_one_hot(11)]

        FIX: The original used 'frequency' which doesn't exist in
        node_registry.json from multilayerhin.py.  We use text length
        and word count instead — these vary per node and carry signal
        (longer entity names tend to be more specific).
        """
        print(f"     ⚠  Fallback features — {entity_type}")
        gids = self.get_ordered_gids(entity_type)
        if not gids:
            return np.array([])

        type_idx = ALL_ENTITY_TYPES.index(entity_type) if entity_type in ALL_ENTITY_TYPES else 0
        feats = []
        for gid in gids:
            text = (self._node_attr(gid, "text")
                    or self._node_attr(gid, "node_text") or "")
            text_len   = float(len(text))
            word_count = float(len(text.split()))
            oh = [0.0] * len(ALL_ENTITY_TYPES)
            oh[type_idx] = 1.0
            feats.append([text_len, np.log1p(text_len), word_count] + oh)
        return np.array(feats, dtype=np.float32)

    # ── FEATURE 2: Structural ─────────────────────────────────────────────────

    def build_structural_features(self, entity_type: str) -> np.ndarray:
        """
        Builds a (N, 10) structural feature matrix per node:
          [in_deg, out_deg, total_deg,              — raw degree
           cross_layer_in, cross_layer_out,         — cross-layer degree
           within_layer_in, within_layer_out,       — within-layer degree
           pagerank,                                — from sym similarity matrix
           in_deg_log, out_deg_log]                 — log-scaled degrees
        """
        print(f"  📊 Structural features — {entity_type}")
        gids = self.get_ordered_gids(entity_type)
        if not gids:
            return np.array([])

        n = len(gids)
        in_deg   = np.zeros(n, dtype=np.float32)
        out_deg  = np.zeros(n, dtype=np.float32)
        cross_in = np.zeros(n, dtype=np.float32)
        cross_out= np.zeros(n, dtype=np.float32)
        with_in  = np.zeros(n, dtype=np.float32)
        with_out = np.zeros(n, dtype=np.float32)

        src_layer = LAYER_MAP.get(entity_type, "")

        # Scan all relation adjacency files in hin_graph_out/relations/
        rel_dir = self.hin_dir / "relations"
        for npz_file in rel_dir.glob("*.npz"):
            # filename: SrcType__RELATION__DstType.npz
            if "_meta" in npz_file.stem:
                continue
            parts = npz_file.stem.split("__")
            if len(parts) != 3:
                continue
            src_t, _rel, dst_t = parts

            try:
                adj = load_npz(npz_file)
            except Exception:
                continue

            dst_layer = LAYER_MAP.get(dst_t, "")
            is_cross  = (src_layer != dst_layer)

            if src_t == entity_type:
                # This node type is on the source side
                row_sums = np.array(adj.sum(axis=1)).flatten()
                if len(row_sums) == n:
                    out_deg += row_sums
                    if is_cross:
                        cross_out += row_sums
                    else:
                        with_out  += row_sums

            if dst_t == entity_type:
                # This node type is on the destination side
                col_sums = np.array(adj.sum(axis=0)).flatten()
                if len(col_sums) == n:
                    in_deg += col_sums
                    if is_cross:
                        cross_in += col_sums
                    else:
                        with_in  += col_sums

        total_deg = in_deg + out_deg
        pagerank  = self._compute_pagerank(entity_type, n)

        feats = np.stack([
            in_deg, out_deg, total_deg,
            cross_in, cross_out,
            with_in,  with_out,
            pagerank,
            np.log1p(in_deg), np.log1p(out_deg),
        ], axis=1).astype(np.float32)

        print(f"     ✓ {feats.shape}")
        return feats

    def _compute_pagerank(self, entity_type: str, n: int,
                          damping: float = 0.85, max_iter: int = 100) -> np.ndarray:
        """
        Approximate PageRank from the symmetric similarity matrix
        (combined_similarity_sym.npz) produced by metapath_scm.py.
        Falls back to uniform if the file does not exist.
        """
        sym_file = self.metapath_dir / entity_type / "combined_similarity_sym.npz"
        if not sym_file.exists():
            return np.ones(n, dtype=np.float32) / n

        try:
            S = load_npz(sym_file)
            if S.shape[0] != n:
                return np.ones(n, dtype=np.float32) / n

            row_sums = np.array(S.sum(axis=1)).flatten()
            row_sums[row_sums == 0] = 1.0
            D_inv = csr_matrix(
                (1.0 / row_sums, (range(n), range(n))), shape=(n, n))
            P  = D_inv @ S
            pr = np.ones(n, dtype=np.float32) / n
            for _ in range(max_iter):
                pr_new = damping * P.T @ pr + (1 - damping) / n
                if np.linalg.norm(pr_new - pr, 1) < 1e-6:
                    break
                pr = pr_new
            return pr.astype(np.float32)
        except Exception:
            return np.ones(n, dtype=np.float32) / n

    # ── FEATURE 3: Meta-path similarity features ──────────────────────────────

    def build_metapath_features(self, entity_type: str,
                                top_k: int = 50) -> np.ndarray:
        """
        Builds meta-path feature block with variable width:
          Symmetric block  (4 dims): [mean_sim, max_sim, std_sim, n_neighbors]
            from combined_similarity_sym.npz (square, same-type similarity)
          Causal block     (4 dims): same statistics aggregated across ALL
            individual DirectionalSim files in similarities_directional/
            → zeros for SIMILARITY_ONLY_TYPES

        FIX: metapath_scm.py does NOT produce combined_similarity_causal.npz.
        It saves individual files like CAU1_directional.npz, CAU2_directional.npz.
        We scan them all and aggregate stats across paths.

        FIX: Causal DirectionalSim matrices are RECTANGULAR (e.g., RiskEvent x
        FinancialImpact), not square.  We extract row-wise stats without
        self-loop removal since source and target types differ.
        """
        print(f"  🛤  Meta-path features — {entity_type}")
        gids = self.get_ordered_gids(entity_type)
        if not gids:
            return np.array([])
        n = len(gids)

        # Symmetric block — from combined_similarity_sym.npz (square matrix)
        sym_block = self._sym_stats_block(entity_type, n, top_k)

        # Causal block — aggregated from individual directional files
        if entity_type in CAUSAL_SOURCE_TYPES:
            causal_block = self._causal_stats_block(entity_type, n, top_k)
        else:
            causal_block = np.zeros((n, 4), dtype=np.float32)

        feats = np.hstack([sym_block, causal_block])
        print(f"     ✓ {feats.shape}  (sym + causal blocks)")
        return feats

    def _sym_stats_block(self, entity_type: str, n: int,
                         top_k: int) -> np.ndarray:
        """
        Load combined_similarity_sym.npz (square, same-type) and compute
        4-dim stats per node: [mean_topk, max, std_topk, n_nonzero].
        """
        sim_file = self.metapath_dir / entity_type / "combined_similarity_sym.npz"
        if not sim_file.exists():
            return np.zeros((n, 4), dtype=np.float32)

        try:
            S = load_npz(sim_file)
            if S.shape[0] != n:
                print(f"     ⚠  sym shape mismatch: {S.shape[0]} vs {n}")
                return np.zeros((n, 4), dtype=np.float32)
        except Exception:
            return np.zeros((n, 4), dtype=np.float32)

        feats = np.zeros((n, 4), dtype=np.float32)
        for i in range(n):
            row = np.array(S[i].todense()).flatten()
            row[i] = 0.0          # exclude self-loop (square matrix)
            nnz = np.count_nonzero(row)
            if nnz == 0:
                continue
            topk_idx  = np.argsort(row)[-top_k:]
            topk_vals = row[topk_idx]
            feats[i] = [
                float(np.mean(topk_vals)),
                float(np.max(row)),
                float(np.std(topk_vals)),
                float(nnz),
            ]
        return feats

    def _causal_stats_block(self, entity_type: str, n: int,
                            top_k: int) -> np.ndarray:
        """
        Scan all individual DirectionalSim files in
          metapath_out/<EntityType>/similarities_directional/*_directional.npz
        and compute aggregated 4-dim stats per source node.

        CRITICAL DIFFERENCE FROM SYMMETRIC:
        - These matrices are RECTANGULAR (e.g., RiskEvent × FinancialImpact)
        - We only use matrices where shape[0] == n (this entity is the source)
        - No self-loop removal (source and target types differ)
        - Stats are aggregated across all causal paths via element-wise max
        """
        causal_dir = self.metapath_dir / entity_type / "similarities_directional"
        if not causal_dir.exists():
            return np.zeros((n, 4), dtype=np.float32)

        # Collect all directional similarity files
        dir_files = sorted(causal_dir.glob("*_directional.npz"))
        if not dir_files:
            return np.zeros((n, 4), dtype=np.float32)

        # Aggregate stats across all causal path matrices
        agg_mean = np.zeros(n, dtype=np.float32)
        agg_max  = np.zeros(n, dtype=np.float32)
        agg_std  = np.zeros(n, dtype=np.float32)
        agg_nnz  = np.zeros(n, dtype=np.float32)
        paths_counted = 0

        for f in dir_files:
            try:
                S = load_npz(f)
            except Exception:
                continue

            # Only use matrices where this entity type is the source
            # (shape[0] must match n)
            if S.shape[0] != n:
                continue

            paths_counted += 1
            for i in range(n):
                row = np.array(S[i].todense()).flatten()
                # NO self-loop removal — source and target are different types
                nnz = np.count_nonzero(row)
                if nnz == 0:
                    continue
                topk_idx  = np.argsort(row)[-min(top_k, len(row)):]
                topk_vals = row[topk_idx]
                # Take element-wise max across paths (worst-case exposure)
                agg_mean[i] = max(agg_mean[i], float(np.mean(topk_vals)))
                agg_max[i]  = max(agg_max[i],  float(np.max(row)))
                agg_std[i]  = max(agg_std[i],  float(np.std(topk_vals)))
                agg_nnz[i]  = max(agg_nnz[i],  float(nnz))

        if paths_counted > 0:
            print(f"     ✓ Aggregated {paths_counted} causal paths for {entity_type}")

        return np.stack([agg_mean, agg_max, agg_std, agg_nnz], axis=1)

    # ── FEATURE 4: Layer one-hot ──────────────────────────────────────────────

    def build_layer_features(self, entity_type: str) -> np.ndarray:
        """
        Returns (N, 4) one-hot [L1, L2, L3, L4] repeated for every node.
        Unique to SCM — CTI had no layer concept.
        """
        gids = self.get_ordered_gids(entity_type)
        if not gids:
            return np.array([])
        n = len(gids)
        layer = LAYER_MAP.get(entity_type, "")
        oh    = [float(layer == L) for L in LAYER_ORDER]
        return np.tile(oh, (n, 1)).astype(np.float32)

    # ── FEATURE 5: Domain-specific signals ───────────────────────────────────

    def build_domain_features(self, entity_type: str) -> np.ndarray:
        """
        Entity-type-specific handcrafted features:

          Supplier        → tier_level one-hot [T1, T2, T3]  (3 dims)
          RiskEvent       → risk_category one-hot (8 dims)
          PolicyEvent     → policy_category one-hot (5 dims)
          BankruptcyEvent → scalar severity (1 dim)
          FinancialImpact → normalised magnitude (1 dim)
          Others          → empty (0 dims, skipped)

        These capture SCM-domain semantics that transformers may under-weight
        unless fine-tuned on supply chain text.
        """
        gids = self.get_ordered_gids(entity_type)
        if not gids:
            return np.array([])

        feats = []
        for gid in gids:
            feats.append(self._domain_vector(entity_type, gid))

        arr = np.array(feats, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        return arr

    def _domain_vector(self, entity_type: str, gid: int) -> List[float]:
        text = (
            self._node_attr(gid, "text") or
            self._node_attr(gid, "node_text") or ""
        ).lower()

        if entity_type == "Supplier":
            tier_str = (self._node_attr(gid, "tier_level") or text).lower()
            oh = [0.0, 0.0, 0.0]
            for kw, idx in TIER_KEYWORDS.items():
                if kw in tier_str:
                    oh[idx] = 1.0
                    break
            return oh                                                  # 3 dims

        if entity_type == "RiskEvent":
            oh = [0.0] * len(RISK_KEYWORDS)
            for kw, idx in RISK_KEYWORDS.items():
                if kw in text:
                    oh[idx] = 1.0
            return oh                                                  # 8 dims

        if entity_type == "PolicyEvent":
            oh = [0.0] * len(POLICY_KEYWORDS)
            for kw, idx in POLICY_KEYWORDS.items():
                if kw in text:
                    oh[idx] = 1.0
            return oh                                                  # 5 dims

        if entity_type == "BankruptcyEvent":
            # Presence flag — could be extended with severity from attributes
            severity = float(self._node_attr(gid, "severity") or 1.0)
            return [min(severity / 10.0, 1.0)]                        # 1 dim

        if entity_type == "FinancialImpact":
            # Normalised magnitude (log-scaled USD equivalent if available)
            magnitude = float(self._node_attr(gid, "magnitude") or 0.0)
            return [np.log1p(magnitude) / 20.0]                       # 1 dim

        # OEM, Component, RawMaterial, Region, Facility, LogisticsNode
        # → no specific domain signal; skip (returns empty, not concatenated)
        return []

    # ── COMBINE + NORMALISE ───────────────────────────────────────────────────

    def build_all_features(self, entity_type: str,
                           use_transformers: bool = True,
                           metapath_top_k:   int  = 50,
                           batch_size:       int  = 32) -> Tuple[np.ndarray, dict]:
        """
        Build and concatenate all feature components for one entity type.

        Returns:
            features : (N, D) z-score normalised float32 array
            meta     : dict recording per-component dimensions
        """
        print(f"\n{'═'*60}")
        print(f"  BUILDING FEATURES: {entity_type}  "
              f"[{LAYER_MAP.get(entity_type, '?')}]")
        print(f"{'═'*60}")

        blocks: List[np.ndarray] = []
        dims:   dict             = {}

        # 1. Semantic
        sem = (self.build_transformer_features(entity_type, batch_size)
               if use_transformers
               else self._build_fallback_text_features(entity_type))
        if sem.size > 0:
            blocks.append(sem)
            dims["semantic"] = sem.shape[1]

        # 2. Structural
        struct = self.build_structural_features(entity_type)
        if struct.size > 0:
            blocks.append(struct)
            dims["structural"] = struct.shape[1]

        # 3. Meta-path
        mp = self.build_metapath_features(entity_type, top_k=metapath_top_k)
        if mp.size > 0:
            blocks.append(mp)
            dims["metapath_sym"]   = 4
            dims["metapath_causal"]= 4

        # 4. Layer one-hot
        layer = self.build_layer_features(entity_type)
        if layer.size > 0:
            blocks.append(layer)
            dims["layer_onehot"] = layer.shape[1]

        # 5. Domain-specific
        domain = self.build_domain_features(entity_type)
        if domain.size > 0 and domain.ndim == 2:
            blocks.append(domain)
            dims["domain"] = domain.shape[1]

        if not blocks:
            print(f"  ⚠  No features for {entity_type}")
            return np.array([]), dims

        combined = np.hstack(blocks)

        # Z-score normalise per feature dimension
        mean = combined.mean(axis=0, keepdims=True)
        std  = combined.std( axis=0, keepdims=True)
        std[std == 0] = 1.0
        combined = ((combined - mean) / std).astype(np.float32)

        print(f"\n  ✅ Final feature matrix: {combined.shape}  dims={dims}")
        return combined, dims

    # ── SAVE ─────────────────────────────────────────────────────────────────

    def save_features(self, entity_type: str,
                      features: np.ndarray, dims: dict):
        """Save feature matrix + per-type metadata to output_dir."""
        feat_file = self.output_dir / f"features_{entity_type}.npy"
        np.save(feat_file, features)

        meta = {
            "entity_type": entity_type,
            "layer":       LAYER_MAP.get(entity_type, "?"),
            "num_nodes":   int(features.shape[0]),
            "feature_dim": int(features.shape[1]),
            "component_dims": dims,
            "mean":        float(features.mean()),
            "std":         float(features.std()),
        }
        meta_file = self.output_dir / f"features_{entity_type}_meta.json"
        with open(meta_file, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)

        print(f"  💾 Saved → {feat_file.name}  ({features.shape})")

    # ── MAIN PIPELINE ─────────────────────────────────────────────────────────

    def build_all_entity_types(self,
                               use_transformers: bool = True,
                               metapath_top_k:   int  = 50,
                               batch_size:       int  = 32):
        """Build features for all 11 SCM entity types and write catalogue."""
        print("\n" + "═" * 70)
        print("  SCM NODE FEATURE BUILDER — Automobile Supply Chain")
        print("═" * 70)

        entity_types = self.get_entity_types()
        print(f"\n  Found entity types: {entity_types}")

        catalogue = {}

        for etype in entity_types:
            features, dims = self.build_all_features(
                etype,
                use_transformers=use_transformers,
                metapath_top_k=metapath_top_k,
                batch_size=batch_size,
            )
            if features.size > 0:
                self.save_features(etype, features, dims)
                catalogue[etype] = {
                    "layer":       LAYER_MAP.get(etype, "?"),
                    "num_nodes":   int(features.shape[0]),
                    "feature_dim": int(features.shape[1]),
                    "component_dims": dims,
                }
            else:
                print(f"  ⚠  Skipping {etype} (no features)")

        # Write summary catalogue
        cat_file = self.output_dir / "feature_catalogue.json"
        with open(cat_file, "w", encoding="utf-8") as fh:
            json.dump(catalogue, fh, indent=2)
        print(f"\n  📋 Catalogue saved → {cat_file.name}")

        print("\n" + "═" * 70)
        print("  ✅ NODE FEATURE BUILD COMPLETE")
        print("═" * 70)
        return catalogue


# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Build node features for Automobile SCM HIN",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full run (all 11 entity types, with transformer)
  python build_node_features_scm.py

  # Skip transformer (faster, lower quality)
  python build_node_features_scm.py --no-transformers

  # Custom paths
  python build_node_features_scm.py \\
    --hin-dir     hin_graph_out \\
    --metapath-dir metapath_out \\
    --output      node_features_scm

Output structure:
  node_features_scm/
  ├── features_Supplier.npy        features_Supplier_meta.json
  ├── features_OEM.npy             features_OEM_meta.json
  ├── features_Component.npy       ...
  ├── features_RawMaterial.npy
  ├── features_Region.npy
  ├── features_Facility.npy
  ├── features_LogisticsNode.npy
  ├── features_RiskEvent.npy
  ├── features_PolicyEvent.npy
  ├── features_BankruptcyEvent.npy
  ├── features_FinancialImpact.npy
  └── feature_catalogue.json
        """,
    )
    parser.add_argument("--hin-dir",      "-i", default="hin_graph_out",
                        help="Multilayer HIN output dir (default: hin_graph_out)")
    parser.add_argument("--metapath-dir", "-m", default="metapath_out",
                        help="Meta-path output dir (default: metapath_out)")
    parser.add_argument("--output",       "-o", default="node_features_scm",
                        help="Output dir (default: node_features_scm)")
    parser.add_argument("--no-transformers", action="store_true",
                        help="Use fallback features (skip transformer)")
    parser.add_argument("--model",   default="microsoft/deberta-v3-small",
                        help="HuggingFace model name for semantic embedding")
    parser.add_argument("--top-k",   type=int, default=50,
                        help="Top-K neighbours for meta-path stats (default: 50)")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Transformer encoding batch size (default: 32)")
    parser.add_argument("--entity-type", "-t", nargs="+", default=None,
                        help="Run for specific entity type(s) only")
    args = parser.parse_args()

    builder = SCMNodeFeatureBuilder(
        hin_dir      = args.hin_dir,
        metapath_dir = args.metapath_dir,
        output_dir   = args.output,
    )

    # Optionally override transformer model
    if TRANSFORMERS_AVAILABLE and not args.no_transformers:
        builder._init_transformer(args.model)

    if args.entity_type:
        # Run for specific types only
        for etype in args.entity_type:
            if etype not in ALL_ENTITY_TYPES:
                print(f"  ⚠  Unknown entity type: {etype}")
                continue
            feats, dims = builder.build_all_features(
                etype,
                use_transformers=not args.no_transformers,
                metapath_top_k=args.top_k,
                batch_size=args.batch_size,
            )
            if feats.size > 0:
                builder.save_features(etype, feats, dims)
    else:
        builder.build_all_entity_types(
            use_transformers=not args.no_transformers,
            metapath_top_k=args.top_k,
            batch_size=args.batch_size,
        )

    print("\n✅ Done.")


if __name__ == "__main__":
    main()