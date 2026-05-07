import json
import heapq
import argparse
import numpy as np
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Optional, Set

import torch
from torch_geometric.data import HeteroData

# ══════════════════════════════════════════════════════════════════════════════
#  SCM SCHEMA
# ══════════════════════════════════════════════════════════════════════════════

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

CAUSAL_FLOW_ORDER = ["L3_Risk", "L2_Geographic", "L1_Physical", "L4_Financial"]
RISK_NODE_TYPES   = {"RiskEvent", "PolicyEvent", "BankruptcyEvent"}

# Preferred causal direction weights — forward flow gets a bonus
FLOW_BONUS = {
    ("L3_Risk",       "L2_Geographic"): 1.0,   # Risk → Geography
    ("L3_Risk",       "L1_Physical"):   1.0,   # Risk → Physical
    ("L2_Geographic", "L1_Physical"):   0.9,   # Geo → Physical
    ("L1_Physical",   "L1_Physical"):   0.8,   # intra-physical (supply chain)
    ("L2_Geographic", "L2_Geographic"): 0.8,   # intra-geographic
    ("L1_Physical",   "L4_Financial"):  0.9,   # Physical → Financial
    ("L3_Risk",       "L4_Financial"):  0.9,   # Risk → Financial
}
DEFAULT_FLOW_BONUS = 0.5  # backward or unrecognised flow


# ══════════════════════════════════════════════════════════════════════════════
#  NAME RESOLUTION
# ══════════════════════════════════════════════════════════════════════════════

def load_node_names(hin_dir: str) -> Dict[Tuple[str, int], str]:
    """Load (node_type, local_idx) → human-readable name mapping."""
    names = {}
    hin_path = Path(hin_dir)
    gids_path = hin_path / "nodes" / "type_to_gids.json"
    reg_path  = hin_path / "nodes" / "node_registry.json"

    if not (gids_path.exists() and reg_path.exists()):
        return names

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
                names[(ntype, local_idx)] = name
    return names


# ══════════════════════════════════════════════════════════════════════════════
#  EDGE SCORE COMPUTATION
# ══════════════════════════════════════════════════════════════════════════════

def load_predictions(pred_dir: str) -> dict:
    """Load all saved .npy prediction files."""
    pdir = Path(pred_dir)
    preds = {}

    # Risk scores per node type
    for f in pdir.glob("risk_scores_*.npy"):
        ntype = f.stem.replace("risk_scores_", "")
        preds.setdefault("risk_scores", {})[ntype] = np.load(f)

    # Cascade path edge scores
    cp = pdir / "cascade_path_scores.npy"
    if cp.exists():
        preds["cascade_path_scores"] = np.load(cp)

    # Cascade path edge list
    ce = pdir / "cascade_path_edges.npy"
    if ce.exists():
        preds["cascade_path_edges"] = np.load(ce)

    # Impact severity
    sev = pdir / "impact_severity.npy"
    if sev.exists():
        preds["impact_severity"] = np.load(sev)

    # Embeddings
    embed_dir = pdir / "embeddings"
    if embed_dir.exists():
        for f in embed_dir.glob("embed_*.npy"):
            ntype = f.stem.replace("embed_", "")
            preds.setdefault("embeddings", {})[ntype] = np.load(f)

    return preds


def build_adjacency(data: HeteroData, preds: dict,
                    embeddings: Dict[str, np.ndarray]
                    ) -> Dict[Tuple[str, int], List[Tuple[float, str, int, str, float]]]:
    """
    Build weighted adjacency list from graph edges + GNN predictions.

    For each edge (src_type, src_idx) → (dst_type, dst_idx):
      score = edge_confidence × embedding_similarity × causal_flow_bonus
              × risk_score_of_source (if available)

    Returns: adj[(type, idx)] = [(score, dst_type, dst_idx, relation, raw_conf), ...]
    """
    adj = defaultdict(list)

    # Pre-compute risk score lookups
    risk_scores = preds.get("risk_scores", {})

    for src_t, rel, dst_t in data.edge_types:
        ei = data[src_t, rel, dst_t].edge_index  # [2, E]
        ea = None
        if hasattr(data[src_t, rel, dst_t], "edge_attr"):
            ea = data[src_t, rel, dst_t].edge_attr

        # Skip reverse/similarity edges for cascade path tracing
        if rel.startswith("rev_") or rel.startswith("sim_"):
            continue

        src_layer = LAYER_MAP.get(src_t, "")
        dst_layer = LAYER_MAP.get(dst_t, "")
        flow_bonus = FLOW_BONUS.get((src_layer, dst_layer), DEFAULT_FLOW_BONUS)

        # Get embeddings for cosine similarity
        src_emb = embeddings.get(src_t)
        dst_emb = embeddings.get(dst_t)

        for idx in range(ei.size(1)):
            s_idx = int(ei[0, idx])
            d_idx = int(ei[1, idx])

            # Base confidence from edge attributes
            conf = float(ea[idx, 0]) if ea is not None else 0.5

            # Embedding similarity component
            emb_sim = 0.5  # default
            if src_emb is not None and dst_emb is not None:
                if s_idx < len(src_emb) and d_idx < len(dst_emb):
                    sv = src_emb[s_idx]
                    dv = dst_emb[d_idx]
                    norm_s = np.linalg.norm(sv)
                    norm_d = np.linalg.norm(dv)
                    if norm_s > 0 and norm_d > 0:
                        emb_sim = float(np.dot(sv, dv) / (norm_s * norm_d))
                        emb_sim = (emb_sim + 1.0) / 2.0  # map [-1,1] → [0,1]

            # Source node risk score (higher risk = more likely cascade carrier)
            src_risk = 0.5
            if src_t in risk_scores and s_idx < len(risk_scores[src_t]):
                src_risk = float(risk_scores[src_t][s_idx])
                src_risk = max(0.1, src_risk)  # floor to avoid zeroing out

            # Combined edge cascade score
            score = conf * 0.4 + emb_sim * 0.2 + src_risk * 0.2 + flow_bonus * 0.2

            adj[(src_t, s_idx)].append((score, dst_t, d_idx, rel, conf))

    return adj


# ══════════════════════════════════════════════════════════════════════════════
#  PRIORITY-QUEUE BFS — CASCADE CHAIN RECONSTRUCTION
# ══════════════════════════════════════════════════════════════════════════════

def reconstruct_chains(
    adj: dict,
    seed_nodes: List[Tuple[str, int]],
    max_hops: int = 6,
    min_hops: int = 3,
    top_k: int = 15,
    node_names: Optional[dict] = None,
) -> List[dict]:
    """
    Priority-queue BFS from one or more seed nodes (multi-seed).

    Key design decisions to ensure LONG chains are found:
      1. min_hops — chains shorter than this are discarded
      2. Record-and-continue — when a path reaches a valid terminal,
         we record it AND keep expanding (not either/or)
      3. Hop-normalised scoring — final rank uses geometric mean per hop
         (score^(1/hops)) so 5-hop chains compete fairly with 2-hop ones
      4. Large exploration budget — explores many more partial paths
         before stopping

    Returns top-K highest-scoring full chains, where each chain is:
      [{type, idx, name, relation, edge_score, layer, hop_type}, ...]
    """
    heap = []
    counter = 0
    initial_visited = frozenset(seed_nodes)

    # Seed the heap from every trigger node
    for trigger_type, trigger_idx in seed_nodes:
        initial_name = ""
        if node_names:
            initial_name = node_names.get((trigger_type, trigger_idx), "")

        start_node = {
            "type": trigger_type,
            "idx": trigger_idx,
            "name": initial_name,
            "relation": "TRIGGER",
            "edge_score": 1.0,
            "layer": LAYER_MAP.get(trigger_type, "?"),
            "hop_type": "seed",
        }

        heapq.heappush(heap, (0.0, counter, [start_node], initial_visited))
        counter += 1

    completed_chains = []
    max_explore = top_k * 50  # large budget to find long chains
    explored = 0

    while heap and explored < max_explore:
        neg_score, _, path, visited = heapq.heappop(heap)
        explored += 1

        current = path[-1]
        cur_key = (current["type"], current["idx"])
        num_hops = len(path) - 1

        neighbors = adj.get(cur_key, [])

        # Filter to unvisited neighbors only
        valid_neighbors = [
            (sc, dt, di, rel, rc)
            for sc, dt, di, rel, rc in neighbors
            if (dt, di) not in visited
        ]

        is_terminal = (not valid_neighbors) or (num_hops >= max_hops)

        # ── Record this path if it meets min_hops ────────────────────
        if num_hops >= min_hops:
            intra_hops = sum(
                1 for s in path if s.get("hop_type", "").startswith("intra-")
            )
            cross_hops = sum(
                1 for s in path if s.get("hop_type", "").startswith("cross:")
            )
            raw_score = np.exp(-neg_score)
            # Geometric mean per hop — fair comparison across chain lengths
            norm_score = raw_score ** (1.0 / num_hops) if num_hops > 0 else raw_score

            completed_chains.append({
                "chain": path,
                "total_score": raw_score,
                "norm_score": round(norm_score, 4),
                "num_hops": num_hops,
                "intra_layer_hops": intra_hops,
                "cross_layer_hops": cross_hops,
                "reaches_financial": any(
                    s["type"] == "FinancialImpact" for s in path
                ),
                "layers_crossed": list(dict.fromkeys(
                    LAYER_MAP.get(s["type"], "?") for s in path
                )),
            })

        # ── Keep expanding if not at max_hops ────────────────────────
        if is_terminal:
            continue

        for score, dst_type, dst_idx, rel, raw_conf in valid_neighbors:
            dst_key = (dst_type, dst_idx)

            dst_name = ""
            if node_names:
                dst_name = node_names.get(dst_key, "")

            # Classify hop
            src_layer = LAYER_MAP.get(current["type"], "?")
            dst_layer = LAYER_MAP.get(dst_type, "?")
            if src_layer == dst_layer:
                hop_type = f"intra-{src_layer}"
            else:
                hop_type = f"cross:{src_layer}→{dst_layer}"

            new_step = {
                "type": dst_type,
                "idx": dst_idx,
                "name": dst_name,
                "relation": rel,
                "edge_score": round(score, 4),
                "layer": dst_layer,
                "hop_type": hop_type,
            }

            new_path = path + [new_step]
            new_visited = visited | {dst_key}
            new_neg_score = neg_score - np.log(max(score, 1e-8))

            heapq.heappush(heap, (new_neg_score, counter, new_path, new_visited))
            counter += 1

    # ── Rank: prioritise chains that reach FinancialImpact, then by
    #    normalised score, then by length ──────────────────────────────
    completed_chains.sort(
        key=lambda c: (
            c["reaches_financial"],   # True > False
            c["norm_score"],          # higher is better
            c["num_hops"],            # longer is better (tiebreak)
        ),
        reverse=True,
    )

    # Deduplicate — same node sequence = same chain
    seen_paths = set()
    unique_chains = []
    for c in completed_chains:
        sig = tuple((s["type"], s["idx"]) for s in c["chain"])
        if sig not in seen_paths:
            seen_paths.add(sig)
            unique_chains.append(c)
        if len(unique_chains) >= top_k:
            break

    return unique_chains


# ══════════════════════════════════════════════════════════════════════════════
#  DISPLAY
# ══════════════════════════════════════════════════════════════════════════════

def format_chain(chain: dict, rank: int) -> str:
    """Pretty-print a single chain with hop-type annotations."""
    lines = []
    score = chain["total_score"]
    hops  = chain["num_hops"]
    fin   = "✓ reaches FinancialImpact" if chain["reaches_financial"] else ""
    layers = " → ".join(chain["layers_crossed"])
    intra = chain.get("intra_layer_hops", 0)
    cross = chain.get("cross_layer_hops", 0)

    lines.append(f"  Chain #{rank}  score={score:.4f}  norm={chain.get('norm_score', 0):.4f}  "
                 f"hops={hops} (intra={intra} cross={cross})  {fin}")
    lines.append(f"    Layers: {layers}")
    lines.append(f"    Path:")

    for i, step in enumerate(chain["chain"]):
        name_str = f'"{step["name"]}"' if step.get("name") else ""
        node_label = f'{step["type"]}[{step["idx"]}]'
        layer_tag = f'[{step.get("layer", "?")}]'
        if i == 0:
            lines.append(f"      ● {node_label} {layer_tag} {name_str}")
        else:
            rel = step["relation"]
            sc  = step["edge_score"]
            ht  = step.get("hop_type", "?")
            lines.append(f"      --[{rel} score={sc:.3f} {ht}]--> "
                         f"{node_label} {layer_tag} {name_str}")

    return "\n".join(lines)


def fuzzy_match_nodes(
    query: str,
    target_types: Set[str],
    node_names: Dict[Tuple[str, int], str],
    top_n: int = 5,
) -> List[Tuple[str, int, str, float]]:
    """
    Find nodes whose names best match a free-text query.
    Returns [(node_type, local_idx, name, similarity_score), ...] sorted desc.
    """
    query_lower = query.lower().strip()
    query_tokens = set(query_lower.split())
    candidates = []

    for (ntype, idx), name in node_names.items():
        if ntype not in target_types:
            continue
        name_lower = name.lower()
        name_tokens = set(name_lower.split())

        # Token overlap (Jaccard-like)
        if not query_tokens:
            continue
        overlap = len(query_tokens & name_tokens)
        jaccard = overlap / len(query_tokens | name_tokens) if name_tokens else 0.0

        # Substring bonus
        substr_bonus = 0.0
        if query_lower in name_lower:
            substr_bonus = 0.4
        elif any(qt in name_lower for qt in query_tokens):
            substr_bonus = 0.2

        score = jaccard * 0.6 + substr_bonus

        if score > 0.05:
            candidates.append((ntype, idx, name, score))

    candidates.sort(key=lambda x: x[3], reverse=True)
    return candidates[:top_n]


def find_trigger_nodes(data: HeteroData) -> List[Tuple[str, int]]:
    """Return all risk-type nodes that can serve as cascade triggers."""
    triggers = []
    for rt in sorted(RISK_NODE_TYPES):
        if rt in data.node_types:
            n = data[rt].num_nodes
            for i in range(n):
                triggers.append((rt, i))
    return triggers


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Reconstruct cascade propagation chains from GNN predictions",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--graph", default="augmented_graph/augmented_hetero_graph.pt",
                        help="Path to augmented HeteroData .pt file")
    parser.add_argument("--pred-dir", default="gnn_outputs/predictions",
                        help="Directory containing saved .npy predictions")
    parser.add_argument("--hin-dir", default="hin_graph_out",
                        help="HIN output dir (for node name resolution)")
    parser.add_argument("--trigger-type", default=None,
                        help="Node type of trigger (e.g. RiskEvent)")
    parser.add_argument("--trigger-idx", type=int, default=None,
                        help="Local index of trigger node")
    parser.add_argument("--trigger-text", default=None,
                        help='Free-text trigger, e.g. "semiconductor shortage"')
    parser.add_argument("--region-text", default=None,
                        help='Co-trigger region, e.g. "Taiwan" or "Japan"')
    parser.add_argument("--all-triggers", action="store_true",
                        help="Run chain reconstruction for ALL risk nodes")
    parser.add_argument("--top-k", type=int, default=10,
                        help="Number of top chains per trigger")
    parser.add_argument("--max-hops", type=int, default=6,
                        help="Maximum chain length")
    parser.add_argument("--min-hops", type=int, default=3,
                        help="Minimum chain length (discard shorter paths)")
    parser.add_argument("--output", default=None,
                        help="Save results to JSON file")
    args = parser.parse_args()

    print("═" * 70)
    print("  CASCADE CHAIN RECONSTRUCTION")
    print("  Post-training propagation path analysis")
    print("═" * 70)

    # ── Load graph ────────────────────────────────────────────────────────
    print(f"\n📦 Loading graph from {args.graph}...")
    data = torch.load(args.graph, weights_only=False)
    print(f"  Node types: {data.node_types}")
    print(f"  Edge types: {len(data.edge_types)} relations")

    # ── Load predictions ──────────────────────────────────────────────────
    print(f"\n📊 Loading predictions from {args.pred_dir}...")
    preds = load_predictions(args.pred_dir)
    for k, v in preds.items():
        if isinstance(v, dict):
            print(f"  {k}: {list(v.keys())}")
        elif isinstance(v, np.ndarray):
            print(f"  {k}: shape={v.shape}")

    embeddings = preds.get("embeddings", {})

    # ── Load node names ───────────────────────────────────────────────────
    print(f"\n📝 Loading node names from {args.hin_dir}...")
    node_names = load_node_names(args.hin_dir)
    print(f"  Loaded {len(node_names)} node name mappings")

    # ── Build weighted adjacency ──────────────────────────────────────────
    print(f"\n🔗 Building weighted adjacency from graph + predictions...")
    adj = build_adjacency(data, preds, embeddings)
    total_edges = sum(len(v) for v in adj.values())
    print(f"  Adjacency built: {len(adj)} source nodes, {total_edges} directed edges")

    # ── Determine triggers ────────────────────────────────────────────────
    # Each "trigger group" is a list of seed nodes for one multi-seed BFS run
    trigger_groups = []

    if args.trigger_text:
        # ── Text-based trigger resolution ─────────────────────────────
        print(f"\n🔍 Searching for trigger: \"{args.trigger_text}\"")
        risk_matches = fuzzy_match_nodes(
            args.trigger_text, RISK_NODE_TYPES, node_names, top_n=3
        )
        if not risk_matches:
            print(f"  ⚠  No risk nodes matched \"{args.trigger_text}\"")
            print(f"  Available risk nodes:")
            for (nt, idx), name in sorted(node_names.items()):
                if nt in RISK_NODE_TYPES:
                    print(f"    {nt}[{idx}]: {name}")
            return
        
        best_risk = risk_matches[0]
        print(f"  ✓ Best match: {best_risk[0]}[{best_risk[1]}] "
              f'"{best_risk[2]}" (score={best_risk[3]:.2f})')
        if len(risk_matches) > 1:
            print(f"  Other candidates:")
            for m in risk_matches[1:]:
                print(f"    {m[0]}[{m[1]}] \"{m[2]}\" (score={m[3]:.2f})")

        seeds = [(best_risk[0], best_risk[1])]

        # Optional region co-trigger
        if args.region_text:
            print(f"\n🔍 Searching for region: \"{args.region_text}\"")
            region_matches = fuzzy_match_nodes(
                args.region_text, {"Region"}, node_names, top_n=3
            )
            if region_matches:
                best_region = region_matches[0]
                print(f"  ✓ Best match: Region[{best_region[1]}] "
                      f'"{best_region[2]}" (score={best_region[3]:.2f})')
                seeds.append(("Region", best_region[1]))
            else:
                print(f"  ⚠  No region matched \"{args.region_text}\"")

        trigger_groups.append(seeds)

    elif args.trigger_type and args.trigger_idx is not None:
        trigger_groups.append([(args.trigger_type, args.trigger_idx)])

    elif args.all_triggers:
        for trig in find_trigger_nodes(data):
            trigger_groups.append([trig])

    else:
        # Default: top-5 riskiest RiskEvent nodes
        for rt in sorted(RISK_NODE_TYPES):
            if rt not in data.node_types:
                continue
            n = data[rt].num_nodes
            rs = preds.get("risk_scores", {}).get(rt)
            if rs is not None and len(rs) > 0:
                top_idx = np.argsort(rs)[-min(5, n):][::-1]
                for i in top_idx:
                    trigger_groups.append([(rt, int(i))])
            else:
                for i in range(min(5, n)):
                    trigger_groups.append([(rt, i)])

    print(f"\n🎯 Trigger groups: {len(trigger_groups)}")

    # ── Reconstruct chains ────────────────────────────────────────────────
    all_results = {}

    for seeds in trigger_groups:
        # Label this trigger group
        seed_labels = []
        for st, si in seeds:
            name = node_names.get((st, si), "")
            label = f"{st}[{si}]"
            if name:
                label += f' "{name}"'
            seed_labels.append(label)
        group_label = " + ".join(seed_labels)

        print(f"\n{'─' * 70}")
        print(f"  TRIGGER: {group_label}")
        print(f"{'─' * 70}")

        chains = reconstruct_chains(
            adj=adj,
            seed_nodes=seeds,
            max_hops=args.max_hops,
            min_hops=args.min_hops,
            top_k=args.top_k,
            node_names=node_names,
        )

        if not chains:
            print("  ⚠  No chains found (node may be isolated)")
            continue

        # Stats
        fin_count = sum(1 for c in chains if c["reaches_financial"])
        avg_hops  = np.mean([c["num_hops"] for c in chains])
        avg_score = np.mean([c["total_score"] for c in chains])
        avg_intra = np.mean([c.get("intra_layer_hops", 0) for c in chains])

        print(f"  Found {len(chains)} chains  |  "
              f"avg_hops={avg_hops:.1f}  avg_score={avg_score:.4f}  "
              f"reach_financial={fin_count}/{len(chains)}  "
              f"avg_intra_hops={avg_intra:.1f}")

        for rank, chain in enumerate(chains, 1):
            print(format_chain(chain, rank))

        key = "_".join(f"{st}_{si}" for st, si in seeds)
        all_results[key] = {
            "trigger_seeds": [
                {"type": st, "idx": si,
                 "name": node_names.get((st, si), "")}
                for st, si in seeds
            ],
            "num_chains": len(chains),
            "chains": chains,
        }

    # ── Summary ───────────────────────────────────────────────────────────
    print(f"\n{'═' * 70}")
    print(f"  SUMMARY")
    print(f"{'═' * 70}")
    total_chains = sum(r["num_chains"] for r in all_results.values())
    total_fin = sum(
        sum(1 for c in r["chains"] if c["reaches_financial"])
        for r in all_results.values()
    )
    print(f"  Triggers analysed : {len(all_results)}")
    print(f"  Total chains      : {total_chains}")
    print(f"  Reach financial   : {total_fin}")

    # ── Save to JSON ──────────────────────────────────────────────────────
    out_path = args.output or "gnn_outputs/cascade_chains.json"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    # Convert numpy types for JSON serialization
    def jsonify(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, frozenset):
            return list(obj)
        return obj

    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(all_results, fh, indent=2, default=jsonify, ensure_ascii=False)
    print(f"\n  💾 Results saved → {out_path}")


if __name__ == "__main__":
    main()