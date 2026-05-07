import json
import re
import sys
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

import torch
from torch_geometric.data import HeteroData

try:
    from groq import Groq
except ImportError:
    print("⚠  groq not installed. Run: pip install groq")
    sys.exit(1)

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════════════════

GROQ_API_KEY = "YOUR_API_KEY"  # Get from https://console.groq.com
LLM_MODEL    = "llama-3.3-70b-versatile"  # Free, 30 req/min on Groq

PRED_DIR   = "gnn_outputs/predictions"
HIN_DIR    = "hin_graph_out"
GRAPH_PATH = "augmented_graph/augmented_hetero_graph.pt"

RISK_NODE_TYPES   = {"RiskEvent", "PolicyEvent", "BankruptcyEvent"}
TARGET_NODE_TYPES = {"Supplier", "OEM", "Region", "Facility", "LogisticsNode"}

LAYER_MAP = {
    "OEM": "L1_Physical", "Supplier": "L1_Physical",
    "Component": "L1_Physical", "RawMaterial": "L1_Physical",
    "Region": "L2_Geographic", "Facility": "L2_Geographic",
    "LogisticsNode": "L2_Geographic",
    "RiskEvent": "L3_Risk", "PolicyEvent": "L3_Risk",
    "BankruptcyEvent": "L3_Risk",
    "FinancialImpact": "L4_Financial",
}

CAUSAL_FLOW_ORDER = ["L3_Risk", "L2_Geographic", "L1_Physical", "L4_Financial"]

FLOW_BONUS = {
    ("L3_Risk",       "L2_Geographic"): 1.0,
    ("L3_Risk",       "L1_Physical"):   1.0,
    ("L2_Geographic", "L1_Physical"):   0.9,
    ("L1_Physical",   "L1_Physical"):   0.8,
    ("L2_Geographic", "L2_Geographic"): 0.8,
    ("L1_Physical",   "L4_Financial"):  0.9,
    ("L3_Risk",       "L4_Financial"):  0.9,
}
DEFAULT_FLOW_BONUS = 0.5


# ══════════════════════════════════════════════════════════════════════════════
#  NODE REGISTRY  (name resolution + fuzzy search)
# ══════════════════════════════════════════════════════════════════════════════

class NodeRegistry:
    def __init__(self, hin_dir: str):
        self._names: Dict[Tuple[str, int], str] = {}
        self._by_type: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
        self._load(hin_dir)

    def _load(self, hin_dir: str):
        gids_path = Path(hin_dir) / "nodes" / "type_to_gids.json"
        reg_path  = Path(hin_dir) / "nodes" / "node_registry.json"
        if not (gids_path.exists() and reg_path.exists()):
            print(f"  ⚠  Registry not found in {hin_dir}/nodes/")
            return
        with open(gids_path, encoding="utf-8") as f:
            type_to_gids = json.load(f)
        with open(reg_path, encoding="utf-8") as f:
            registry = json.load(f)
        for ntype, gids in type_to_gids.items():
            sorted_gids = sorted(int(g) for g in gids)
            for local_idx, gid in enumerate(sorted_gids):
                info = registry.get(str(gid), {})
                name = info.get("node_text", "") if isinstance(info, dict) else str(info)
                if name:
                    self._names[(ntype, local_idx)] = name
                    self._by_type[ntype].append((local_idx, name))
        print(f"  ✓ Registry: {len(self._names)} named nodes across "
              f"{len(self._by_type)} types")

    def name(self, ntype: str, idx: int) -> str:
        return self._names.get((ntype, idx), f"{ntype}_{idx}")

    def search(self, query: str, ntype_filter: Optional[str] = None
               ) -> List[Tuple[str, int, str, float]]:
        """
        Fuzzy substring search.
        Returns [(type, idx, name, match_score), ...] sorted best-first.
        """
        q = query.lower().strip()
        results = []
        for (nt, idx), nm in self._names.items():
            if ntype_filter and nt != ntype_filter:
                continue
            nm_lower = nm.lower()
            if q in nm_lower:
                # Score: exact match > starts-with > contains; shorter = better
                if nm_lower == q:
                    score = 1.0
                elif nm_lower.startswith(q):
                    score = 0.9
                else:
                    score = 0.5 + 0.4 * (len(q) / max(len(nm_lower), 1))
                results.append((nt, idx, nm, score))
        results.sort(key=lambda x: -x[3])
        return results

    def all_of_type(self, ntype: str) -> List[Tuple[int, str]]:
        return self._by_type.get(ntype, [])


# ══════════════════════════════════════════════════════════════════════════════
#  PREDICTION STORE  (loads .npy files)
# ══════════════════════════════════════════════════════════════════════════════

class PredictionStore:
    def __init__(self, pred_dir: str):
        self.pred_dir = Path(pred_dir)
        self.risk_scores: Dict[str, np.ndarray] = {}
        self.cascade_reach: Dict[str, np.ndarray] = {}
        self.path_scores: Dict[Tuple[str, str, str], np.ndarray] = {}
        self.impact_severity: Optional[np.ndarray] = None
        self.substitution_sim: Optional[np.ndarray] = None
        self._load()

    def _load(self):
        p = self.pred_dir
        if not p.exists():
            print(f"  ⚠  Predictions directory not found: {p}")
            return
        for f in p.glob("risk_scores_*.npy"):
            self.risk_scores[f.stem.replace("risk_scores_", "")] = np.load(f).squeeze()
        for f in p.glob("cascade_reach_*.npy"):
            self.cascade_reach[f.stem.replace("cascade_reach_", "")] = np.load(f)
        for f in p.glob("path_scores_*.npy"):
            parts = f.stem.replace("path_scores_", "").split("__")
            if len(parts) == 3:
                self.path_scores[tuple(parts)] = np.load(f).squeeze()
        sev = p / "impact_severity.npy"
        if sev.exists():
            self.impact_severity = np.load(sev).squeeze()
        sim = p / "substitution_similarity.npy"
        if sim.exists():
            self.substitution_sim = np.load(sim)

        print(f"  ✓ Predictions: {len(self.risk_scores)} risk, "
              f"{len(self.cascade_reach)} reach, "
              f"{len(self.path_scores)} path, "
              f"sev={'✓' if self.impact_severity is not None else '✗'}, "
              f"sub={'✓' if self.substitution_sim is not None else '✗'}")


# ══════════════════════════════════════════════════════════════════════════════
#  CHAIN RECONSTRUCTION  (lightweight port from reconstruct_path.py)
# ══════════════════════════════════════════════════════════════════════════════

def build_adjacency(data: HeteroData, embeddings: Dict[str, np.ndarray],
                    risk_scores: Dict[str, np.ndarray]) -> dict:
    """Build weighted adjacency from graph + GNN predictions."""
    import heapq
    adj = defaultdict(list)

    for src_t, rel, dst_t in data.edge_types:
        if rel.startswith("rev_") or rel.startswith("sim_"):
            continue
        ei = data[src_t, rel, dst_t].edge_index
        ea = getattr(data[src_t, rel, dst_t], "edge_attr", None)

        src_layer = LAYER_MAP.get(src_t, "")
        dst_layer = LAYER_MAP.get(dst_t, "")
        flow_bonus = FLOW_BONUS.get((src_layer, dst_layer), DEFAULT_FLOW_BONUS)

        src_emb = embeddings.get(src_t)
        dst_emb = embeddings.get(dst_t)

        for idx in range(ei.size(1)):
            s_idx, d_idx = int(ei[0, idx]), int(ei[1, idx])
            conf = float(ea[idx, 0]) if ea is not None else 0.5

            emb_sim = 0.5
            if src_emb is not None and dst_emb is not None:
                if s_idx < len(src_emb) and d_idx < len(dst_emb):
                    sv, dv = src_emb[s_idx], dst_emb[d_idx]
                    n1, n2 = np.linalg.norm(sv), np.linalg.norm(dv)
                    if n1 > 0 and n2 > 0:
                        emb_sim = float(np.dot(sv, dv) / (n1 * n2))
                        emb_sim = (emb_sim + 1) / 2  # to [0,1]

            risk_mult = 1.0
            rs = risk_scores.get(src_t)
            if rs is not None and s_idx < len(rs):
                risk_mult = 0.5 + float(rs[s_idx])

            score = conf * emb_sim * flow_bonus * risk_mult
            score = max(min(score, 1.0), 0.01)
            adj[(src_t, s_idx)].append((score, dst_t, d_idx, rel, conf))

    return dict(adj)


def reconstruct_chains(adj: dict, trigger_type: str, trigger_idx: int,
                       node_names: dict, max_hops: int = 6,
                       top_k: int = 10) -> List[dict]:
    """Priority-queue BFS from trigger. Returns top-K chains."""
    import heapq

    start = {"type": trigger_type, "idx": trigger_idx,
             "name": node_names.get((trigger_type, trigger_idx), ""),
             "relation": "TRIGGER", "edge_score": 1.0}

    heap = [(0.0, 0, [start], frozenset([(trigger_type, trigger_idx)]))]
    completed = []
    counter = 1

    while heap and len(completed) < top_k * 5:
        neg_score, _, path, visited = heapq.heappop(heap)
        cur = path[-1]
        cur_key = (cur["type"], cur["idx"])
        neighbors = adj.get(cur_key, [])

        if not neighbors or len(path) > max_hops:
            if len(path) >= 3:
                completed.append({
                    "chain": path,
                    "total_score": float(np.exp(-neg_score)),
                    "num_hops": len(path) - 1,
                    "reaches_financial": any(s["type"] == "FinancialImpact" for s in path),
                    "layers_crossed": list(dict.fromkeys(
                        LAYER_MAP.get(s["type"], "?") for s in path)),
                })
            continue

        for score, dst_t, dst_i, rel, raw_conf in neighbors:
            nk = (dst_t, dst_i)
            if nk in visited:
                continue
            new_step = {
                "type": dst_t, "idx": dst_i,
                "name": node_names.get(nk, ""),
                "relation": rel,
                "edge_score": round(score, 4),
            }
            new_neg = neg_score - np.log(max(score, 1e-10))
            heapq.heappush(heap, (new_neg, counter, path + [new_step],
                                   visited | {nk}))
            counter += 1

    completed.sort(key=lambda c: -c["total_score"])
    return completed[:top_k]


def format_chains_for_llm(chains: List[dict]) -> str:
    """Convert chain list to compact text for LLM context."""
    lines = []
    for i, c in enumerate(chains):
        path_str = " → ".join(
            f"{s['name'] or s['type']+'_'+str(s['idx'])}"
            for s in c["chain"]
        )
        fin = " [reaches FinancialImpact]" if c["reaches_financial"] else ""
        lines.append(f"  Chain {i+1} (score={c['total_score']:.4f}, "
                     f"{c['num_hops']} hops{fin}): {path_str}")
    return "\n".join(lines) if lines else "  No chains reconstructed."


# ══════════════════════════════════════════════════════════════════════════════
#  PREDICTION SERIALIZER  (builds context block for LLM)
# ══════════════════════════════════════════════════════════════════════════════

def serialize_trigger_context(trigger_type: str, trigger_idx: int,
                              reg: NodeRegistry, preds: PredictionStore,
                              chains_text: str, top_k: int = 10,
                              matches: list = None) -> str:
    """Build the full structured context block for one trigger."""
    trigger_name = reg.name(trigger_type, trigger_idx)
    sections = []

    sections.append(f"TRIGGER: {trigger_name} ({trigger_type} #{trigger_idx})")

    # ── Query-relevant entities (specific to user's input) ───────────
    if matches:
        q_lines = []
        seen = set()
        for nt, idx, nm, reason in matches:
            if (nt, idx) in seen:
                continue
            seen.add((nt, idx))
            scores = preds.risk_scores.get(nt)
            risk_str = f"risk={scores[idx]:.3f}" if scores is not None and idx < len(scores) else "no risk score"
            q_lines.append(f"  {nt} #{idx}: {nm} ({risk_str})")
            # If it's a supplier, also show its substitutes
            if nt == "Supplier" and preds.substitution_sim is not None:
                sim = preds.substitution_sim
                if idx < sim.shape[0]:
                    row = sim[idx].copy()
                    row[idx] = -999
                    top5 = np.argsort(row)[-5:][::-1]
                    subs = ", ".join(f"{reg.name('Supplier', j)} ({row[j]:.2f})"
                                     for j in top5 if row[j] > -999)
                    q_lines.append(f"    Top-5 substitutes: {subs}")
            # If it's an OEM, show its risk + which triggers affect it most
            if nt == "OEM":
                for rt, reach_arr in preds.cascade_reach.items():
                    col = reach_arr[:, idx] if idx < reach_arr.shape[1] else None
                    if col is not None and col.max() > 0.05:
                        top_t = np.argsort(col)[-3:][::-1]
                        trigs = ", ".join(f"{reg.name(rt, t)} ({col[t]:.3f})"
                                          for t in top_t if col[t] > 0.01)
                        q_lines.append(f"    Vulnerable to ({rt}): {trigs}")
        if q_lines:
            sections.append("QUERY-MENTIONED ENTITIES (from user's input text):\n"
                            + "\n".join(q_lines))

    # Risk scores (global top-k for context)
    risk_lines = []
    for nt in sorted(TARGET_NODE_TYPES):
        scores = preds.risk_scores.get(nt)
        if scores is None:
            continue
        k = min(top_k, len(scores))
        top_idx = np.argsort(scores)[-k:][::-1]
        ranked = ", ".join(f"{reg.name(nt, i)} ({scores[i]:.3f})" for i in top_idx[:5])
        risk_lines.append(f"  {nt}: {ranked}")
    if risk_lines:
        sections.append("RISK SCORES — GLOBAL TOP (for comparison):\n" + "\n".join(risk_lines))

    # Cascade reach
    reach_arr = preds.cascade_reach.get(trigger_type)
    if reach_arr is not None and trigger_idx < reach_arr.shape[0]:
        row = reach_arr[trigger_idx]
        n_hit = int((row > 0.1).sum())
        top_oems = np.argsort(row)[-5:][::-1]
        oem_str = ", ".join(f"{reg.name('OEM', i)} ({row[i]:.3f})"
                             for i in top_oems if row[i] > 0.01)
        sections.append(f"CASCADE REACH: {n_hit} of {row.shape[0]} OEMs affected "
                        f"(total reach score: {row.sum():.3f})\n"
                        f"  Strongest: {oem_str}")

    # Chains
    sections.append(f"CASCADE PROPAGATION CHAINS:\n{chains_text}")

    # Impact severity
    if preds.impact_severity is not None:
        sev = preds.impact_severity
        k = min(5, len(sev))
        top_idx = np.argsort(sev)[-k:][::-1]
        sev_str = ", ".join(f"{reg.name('FinancialImpact', i)} ({sev[i]:.3f})"
                             for i in top_idx)
        sections.append(f"IMPACT SEVERITY (FinancialImpact nodes):\n"
                        f"  Range: {sev.min():.3f} – {sev.max():.3f} "
                        f"(mean {sev.mean():.3f})\n"
                        f"  Top: {sev_str}")

    # Substitutions
    sim = preds.substitution_sim
    risk_s = preds.risk_scores.get("Supplier")
    if sim is not None:
        if risk_s is not None:
            showcase = np.argsort(risk_s)[-5:][::-1]
        else:
            showcase = list(range(min(5, sim.shape[0])))
        sub_lines = []
        for si in showcase:
            row = sim[si].copy()
            row[si] = -999
            top3 = np.argsort(row)[-3:][::-1]
            subs = ", ".join(f"{reg.name('Supplier', j)} ({row[j]:.2f})"
                             for j in top3 if row[j] > -999)
            risk_str = f" risk={risk_s[si]:.3f}" if risk_s is not None else ""
            sub_lines.append(f"  {reg.name('Supplier', si)}{risk_str} → {subs}")
        sections.append("SUPPLIER SUBSTITUTIONS (high-risk suppliers):\n"
                        + "\n".join(sub_lines))

    return "\n\n".join(sections)


def serialize_global_context(reg: NodeRegistry, preds: PredictionStore,
                             top_k: int = 10) -> str:
    """Global summary context block (no specific trigger)."""
    sections = ["MODE: GLOBAL RISK SUMMARY"]

    # Risk scores
    for nt in sorted(TARGET_NODE_TYPES):
        scores = preds.risk_scores.get(nt)
        if scores is None:
            continue
        k = min(top_k, len(scores))
        top_idx = np.argsort(scores)[-k:][::-1]
        ranked = ", ".join(f"{reg.name(nt, i)} ({scores[i]:.3f})" for i in top_idx[:7])
        sections.append(f"RISK — {nt}: {ranked}")

    # Top triggers
    for rt, arr in preds.cascade_reach.items():
        impact = arr.sum(axis=1)
        top_t = np.argsort(impact)[-5:][::-1]
        trigs = ", ".join(f"{reg.name(rt, i)} (reach={impact[i]:.3f}, "
                          f"{int((arr[i]>0.1).sum())} OEMs)"
                          for i in top_t)
        sections.append(f"TOP TRIGGERS — {rt}: {trigs}")

    # Severity
    if preds.impact_severity is not None:
        sev = preds.impact_severity
        k = min(5, len(sev))
        top_idx = np.argsort(sev)[-k:][::-1]
        sev_str = ", ".join(f"{reg.name('FinancialImpact', i)} ({sev[i]:.3f})"
                             for i in top_idx)
        sections.append(f"IMPACT SEVERITY: {sev_str}")

    # Substitutions
    sim = preds.substitution_sim
    risk_s = preds.risk_scores.get("Supplier")
    if sim is not None and risk_s is not None:
        showcase = np.argsort(risk_s)[-3:][::-1]
        for si in showcase:
            row = sim[si].copy(); row[si] = -999
            top3 = np.argsort(row)[-3:][::-1]
            subs = ", ".join(f"{reg.name('Supplier', j)} ({row[j]:.2f})"
                             for j in top3)
            sections.append(f"SUBSTITUTION — {reg.name('Supplier', si)} "
                            f"(risk={risk_s[si]:.3f}) → {subs}")

    return "\n\n".join(sections)


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 3: QUERY RESOLVER  (free text → graph nodes)
# ══════════════════════════════════════════════════════════════════════════════

# Common risk-event keywords and their likely node types
RISK_KEYWORDS = {
    "cyberattack": "RiskEvent", "cyber": "RiskEvent", "hack": "RiskEvent",
    "earthquake": "RiskEvent", "flood": "RiskEvent", "tsunami": "RiskEvent",
    "fire": "RiskEvent", "storm": "RiskEvent", "hurricane": "RiskEvent",
    "pandemic": "RiskEvent", "covid": "RiskEvent", "shortage": "RiskEvent",
    "strike": "RiskEvent", "war": "RiskEvent", "conflict": "RiskEvent",
    "embargo": "PolicyEvent", "tariff": "PolicyEvent", "sanction": "PolicyEvent",
    "regulation": "PolicyEvent", "ban": "PolicyEvent", "policy": "PolicyEvent",
    "trade war": "PolicyEvent", "export control": "PolicyEvent",
    "bankruptcy": "BankruptcyEvent", "insolvency": "BankruptcyEvent",
    "default": "BankruptcyEvent", "collapse": "BankruptcyEvent",
    "fails": "RiskEvent", "failure": "RiskEvent", "disruption": "RiskEvent",
}


def resolve_query(query: str, reg: NodeRegistry
                  ) -> List[Tuple[str, int, str, str]]:
    """
    Parse free-text query into matched graph nodes.

    Returns [(node_type, idx, name, match_reason), ...]
    Tries to find both a risk trigger AND a location/entity context.
    """
    q = query.lower().strip()
    matches = []
    seen = set()

    # 1. Direct substring search across all nodes
    direct = reg.search(q)
    for nt, idx, nm, score in direct[:3]:
        key = (nt, idx)
        if key not in seen:
            matches.append((nt, idx, nm, f"direct match '{q}' → {nm}"))
            seen.add(key)

    # 2. Split into tokens and search each
    tokens = re.split(r'[\s,;]+', q)
    # Also try bigrams
    bigrams = [f"{tokens[i]} {tokens[i+1]}" for i in range(len(tokens)-1)]

    # Skip common stopwords that produce noise matches
    STOPWORDS = {"a", "an", "the", "in", "on", "at", "to", "by", "of", "is",
                 "was", "and", "or", "for", "its", "has", "had", "are", "were",
                 "with", "from", "that", "this", "hit", "be", "been"}

    for token in bigrams + tokens:
        if len(token) < 3 or token in STOPWORDS:
            continue

        # Check if it's a risk keyword → search for that event type
        for keyword, preferred_type in RISK_KEYWORDS.items():
            if keyword in token or token in keyword:
                hits = reg.search(token, ntype_filter=preferred_type)
                if not hits:
                    hits = reg.search(keyword, ntype_filter=preferred_type)
                if not hits:
                    # Broaden: search all risk types
                    for rt in RISK_NODE_TYPES:
                        hits.extend(reg.search(token, ntype_filter=rt))
                for nt, idx, nm, score in hits[:2]:
                    key = (nt, idx)
                    if key not in seen:
                        matches.append((nt, idx, nm,
                                        f"risk keyword '{token}' → {nm}"))
                        seen.add(key)
                break

        # General search (regions, suppliers, OEMs, etc.)
        hits = reg.search(token)
        for nt, idx, nm, score in hits[:2]:
            key = (nt, idx)
            if key not in seen:
                matches.append((nt, idx, nm, f"token '{token}' → {nm}"))
                seen.add(key)

    return matches


def pick_trigger(matches: List[Tuple[str, int, str, str]]
                 ) -> Optional[Tuple[str, int, str]]:
    """From resolved matches, pick the best trigger node (risk event type)."""
    for nt, idx, nm, reason in matches:
        if nt in RISK_NODE_TYPES:
            return (nt, idx, nm)
    # If no risk node found, use the first match as a general query focus
    if matches:
        return (matches[0][0], matches[0][1], matches[0][2])
    return None


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 4 & 5: GEMINI LLM LAYER  (narration + Q&A)
# ══════════════════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """You are a senior supply chain risk analyst working with outputs from CASCADE GNN — a multi-objective Graph Neural Network trained on a heterogeneous information network (HIN) of the global automobile supply chain.

You will receive structured prediction data covering 5 objectives:
1. **Risk Scores**: Per-entity disruption exposure (0-1, higher = riskier)
2. **Cascade Reach**: How many OEMs a trigger event can disrupt and how strongly
3. **Cascade Path**: The propagation chain showing how disruption flows through the network
4. **Impact Severity**: Predicted financial damage magnitude (normalized score)
5. **Supplier Substitution**: Similarity-based replacement candidates for at-risk suppliers

YOUR ROLE:
- Interpret these GNN predictions as a domain expert would
- Explain the "story" the data tells: what happened, why it matters, which path the risk took, and what actions to consider
- Ground every claim in the numbers provided — do NOT hallucinate or invent data
- When discussing severity, note that scores are normalized (not raw dollar values)
- When discussing substitution, note similarity scores reflect embedding proximity in the learned GNN space
- Flag if data seems incomplete (e.g., no chains found, low reach scores)
- Be concise but thorough — this is for a professor presentation

FORMATTING:
- Use clear section headers
- Lead with the most important finding about the QUERY-MENTIONED ENTITIES specifically
- Reference the trigger entity and all query-mentioned entities by name with their scores
- End with actionable recommendations including substitution options
- Keep it under 500 words unless the data is very rich"""

QA_SYSTEM_PROMPT = """You are a senior supply chain risk analyst. You have been given prediction data from CASCADE GNN (a multi-objective R-GCN on a 4-layer HIN of the automobile supply chain).

The prediction context below is your PRIMARY source of data. Ground your answers in this data, citing specific scores and entities.

IMPORTANT GUIDELINES:
- Always cite specific numbers (risk scores, reach scores, similarity scores) when available
- You MAY reason, infer, and recommend based on the data — you are an analyst, not a lookup table
- When asked "what if" or "what should" questions, use the substitution scores, risk scores, and cascade paths to reason through the scenario
- When asked "why" questions, explain the graph-structural reasons: risk scores, cascade paths, connectivity patterns
- If a specific entity is mentioned in the query-mentioned entities section, always reference its scores even if it's not in the global top-k
- Do NOT invent numbers that aren't in the data, but DO draw logical conclusions from the numbers that are

PREDICTION CONTEXT:
{context}"""


class LLMNarrator:
    """Handles all LLM interactions via Groq (Llama 3.3 70B): narration and Q&A."""

    def __init__(self):
        self.client = Groq(api_key=GROQ_API_KEY)
        self._context: Optional[str] = None
        self._history: list = []
        print(f"  ✓ Groq/Llama initialized ({LLM_MODEL})")

    def narrate(self, context: str) -> str:
        """Step 4: Generate a natural-language risk report from prediction context."""
        self._context = context
        response = self.client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"══ PREDICTION DATA ══\n{context}\n\n"
                 f"Generate a comprehensive risk analysis report based on this data."},
            ],
            temperature=0.3,
            max_tokens=2048,
        )
        return response.choices[0].message.content

    def start_qa(self, context: str):
        """Step 5: Initialize Q&A chat session with prediction context as backdrop."""
        self._context = context
        system = QA_SYSTEM_PROMPT.format(context=context)
        self._history = [
            {"role": "system", "content": system},
            {"role": "assistant", "content": "I've loaded the CASCADE GNN prediction data. I can see the risk scores, cascade reach, propagation chains, impact severity, and substitution recommendations. Ask me anything about these predictions — I'll ground every answer in the data provided."},
        ]

    def ask(self, question: str) -> str:
        """Ask a follow-up question in Q&A mode."""
        if not self._history:
            return "⚠  Q&A session not started. Run narration first."
        self._history.append({"role": "user", "content": question})
        response = self.client.chat.completions.create(
            model=LLM_MODEL,
            messages=self._history,
            temperature=0.3,
            max_tokens=2048,
        )
        answer = response.choices[0].message.content
        self._history.append({"role": "assistant", "content": answer})
        return answer


# ══════════════════════════════════════════════════════════════════════════════
#  ORCHESTRATOR  (ties Steps 3–5 together)
# ══════════════════════════════════════════════════════════════════════════════

class CascadeAnalyst:
    """
    End-to-end pipeline:
      free-text query → node resolution → chain reconstruction →
      prediction serialization → LLM narration → interactive Q&A
    """

    def __init__(self, pred_dir=PRED_DIR, hin_dir=HIN_DIR, graph_path=GRAPH_PATH):
        print("\n  Loading CASCADE GNN analysis components...")
        self.reg = NodeRegistry(hin_dir)
        self.preds = PredictionStore(pred_dir)
        self.narrator = LLMNarrator()

        # Load graph + build adjacency (needed for chain reconstruction)
        self.graph = None
        self.adj = None
        if Path(graph_path).exists():
            self.graph = torch.load(graph_path, map_location="cpu",
                                     weights_only=False)
            # Load embeddings for adjacency
            embeds = {}
            embed_dir = Path(pred_dir) / "embeddings"
            if embed_dir.exists():
                for f in embed_dir.glob("embed_*.npy"):
                    embeds[f.stem.replace("embed_", "")] = np.load(f)
            self.adj = build_adjacency(self.graph, embeds, self.preds.risk_scores)
            print(f"  ✓ Graph loaded, adjacency built "
                  f"({len(self.adj)} source nodes)")
        else:
            print(f"  ⚠  Graph not found at {graph_path} — "
                  f"chain reconstruction disabled")
        print("  ✓ All components ready\n")

    def analyze(self, query: str, top_k: int = 10) -> str:
        """
        Full pipeline for a free-text query.
        Returns the LLM-generated report.
        """
        print(f"═══════════════════════════════════════════════════════")
        print(f"  Query: \"{query}\"")
        print(f"═══════════════════════════════════════════════════════")

        # Step 3: Resolve query to graph nodes
        print("\n  ── Step 3: Query Resolution ──")
        matches = resolve_query(query, self.reg)
        if not matches:
            return (f"❌ Could not match \"{query}\" to any nodes in the graph. "
                    f"Try specific entity names or risk event types.")

        for nt, idx, nm, reason in matches:
            print(f"    {nt:20s} #{idx:<4d} {nm:40s} ({reason})")

        trigger = pick_trigger(matches)
        if trigger is None:
            return "❌ No suitable trigger node found."

        t_type, t_idx, t_name = trigger
        print(f"\n  Selected trigger: {t_name} ({t_type} #{t_idx})")

        # Chain reconstruction
        chains_text = "  (chain reconstruction not available — graph not loaded)"
        if self.adj is not None:
            chains = reconstruct_chains(
                self.adj, t_type, t_idx, self.reg._names,
                max_hops=6, top_k=8)
            chains_text = format_chains_for_llm(chains)
            print(f"  Chains found: {len(chains)}")

        # Step 2: Serialize predictions
        print("\n  ── Step 2: Prediction Serialization ──")
        if t_type in RISK_NODE_TYPES:
            context = serialize_trigger_context(
                t_type, t_idx, self.reg, self.preds, chains_text, top_k,
                matches=matches)
        else:
            context = serialize_global_context(self.reg, self.preds, top_k)
        print(f"  Context block: {len(context)} chars")

        # Step 4: LLM narration
        print("\n  ── Step 4: LLM Narration ──")
        report = self.narrator.narrate(context)

        # Prepare for Q&A
        self.narrator.start_qa(context)

        return report

    def analyze_global(self, top_k: int = 10) -> str:
        """Global summary — no specific trigger."""
        print("  ── Global Summary Mode ──")
        context = serialize_global_context(self.reg, self.preds, top_k)
        report = self.narrator.narrate(context)
        self.narrator.start_qa(context)
        return report

    def ask(self, question: str) -> str:
        """Q&A follow-up."""
        return self.narrator.ask(question)


# ══════════════════════════════════════════════════════════════════════════════
#  INTERACTIVE MODE
# ══════════════════════════════════════════════════════════════════════════════

def interactive_mode(analyst: CascadeAnalyst):
    """REPL loop: initial query → report → follow-up Q&A."""
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║  CASCADE GNN — Interactive Risk Analysis                     ║")
    print("║  Type a scenario (e.g. 'cyberattack in Taiwan') to begin   ║")
    print("║  Then ask follow-up questions. Type 'new' for a new query. ║")
    print("║  Type 'quit' to exit.                                       ║")
    print("╚══════════════════════════════════════════════════════════════╝\n")

    in_qa = False
    while True:
        try:
            if not in_qa:
                raw = input("🔍 Enter scenario: ").strip()
            else:
                raw = input("❓ Follow-up (or 'new'/'quit'): ").strip()

            if not raw:
                continue
            if raw.lower() in ("quit", "exit", "q"):
                print("Goodbye!")
                break
            if raw.lower() == "new":
                in_qa = False
                continue
            if raw.lower() == "global":
                report = analyst.analyze_global()
                print(f"\n{'─'*60}\n{report}\n{'─'*60}\n")
                in_qa = True
                continue

            if not in_qa:
                # New query
                report = analyst.analyze(raw)
                print(f"\n{'─'*60}\n{report}\n{'─'*60}\n")
                in_qa = True
            else:
                # Q&A follow-up
                answer = analyst.ask(raw)
                print(f"\n{answer}\n")

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"  ⚠  Error: {e}")
            import traceback; traceback.print_exc()


# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="CASCADE GNN — LLM-powered risk analysis (Steps 3–5)")
    parser.add_argument("--pred-dir", default=PRED_DIR)
    parser.add_argument("--hin-dir", default=HIN_DIR)
    parser.add_argument("--graph", default=GRAPH_PATH)
    parser.add_argument("--query", type=str, default=None,
                        help="Scenario query (e.g. 'cyberattack in Taiwan')")
    parser.add_argument("--global-summary", action="store_true",
                        help="Generate global risk summary instead of trigger-specific")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--no-qa", action="store_true",
                        help="Skip interactive Q&A after report")
    parser.add_argument("--output", type=str, default=None,
                        help="Save report to file")
    args = parser.parse_args()

    analyst = CascadeAnalyst(args.pred_dir, args.hin_dir, args.graph)

    if args.global_summary:
        report = analyst.analyze_global(top_k=args.top_k)
        print(f"\n{'─'*60}\n{report}\n{'─'*60}")
        if args.output:
            Path(args.output).write_text(report, encoding="utf-8")
            print(f"  Saved to {args.output}")
        if not args.no_qa:
            interactive_mode(analyst)

    elif args.query:
        report = analyst.analyze(args.query, top_k=args.top_k)
        print(f"\n{'─'*60}\n{report}\n{'─'*60}")
        if args.output:
            Path(args.output).write_text(report, encoding="utf-8")
            print(f"  Saved to {args.output}")
        if not args.no_qa:
            # Enter Q&A mode
            print("\n  Entering Q&A mode (type 'quit' to exit)...\n")
            while True:
                try:
                    q = input("❓ ").strip()
                    if q.lower() in ("quit", "exit", "q", ""):
                        break
                    answer = analyst.ask(q)
                    print(f"\n{answer}\n")
                except KeyboardInterrupt:
                    break

    else:
        # Interactive mode
        interactive_mode(analyst)

    print("\nDone.")


if __name__ == "__main__":
    main()