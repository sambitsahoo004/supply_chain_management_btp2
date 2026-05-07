import json
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

# ══════════════════════════════════════════════════════════════════════════════
#  CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════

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


# ══════════════════════════════════════════════════════════════════════════════
#  NAME RESOLUTION
# ══════════════════════════════════════════════════════════════════════════════

class NodeRegistry:
    """Fast (type, local_idx) ↔ name lookups."""

    def __init__(self, hin_dir: str):
        self._names: Dict[Tuple[str, int], str] = {}
        self._reverse: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
        self._load(hin_dir)

    def _load(self, hin_dir: str):
        hin_path = Path(hin_dir)
        gids_path = hin_path / "nodes" / "type_to_gids.json"
        reg_path  = hin_path / "nodes" / "node_registry.json"

        if not (gids_path.exists() and reg_path.exists()):
            print(f"⚠  Registry files not found in {hin_path / 'nodes'}")
            return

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
                    self._names[(ntype, local_idx)] = name
                    # Index by lowercase for substring search
                    self._reverse[name.lower()].append((ntype, local_idx))

        print(f"  Registry loaded: {len(self._names)} named nodes")

    def name(self, ntype: str, idx: int) -> str:
        return self._names.get((ntype, idx), f"{ntype}_{idx}")

    def search(self, query: str, ntype_filter: Optional[str] = None
               ) -> List[Tuple[str, int, str]]:
        """Substring search → [(type, idx, full_name), ...]"""
        q = query.lower()
        results = []
        for (nt, idx), nm in self._names.items():
            if ntype_filter and nt != ntype_filter:
                continue
            if q in nm.lower():
                results.append((nt, idx, nm))
        return results


# ══════════════════════════════════════════════════════════════════════════════
#  PREDICTION LOADER
# ══════════════════════════════════════════════════════════════════════════════

class PredictionStore:
    """Loads all .npy prediction files into a queryable structure."""

    def __init__(self, pred_dir: str):
        self.pred_dir = Path(pred_dir)
        self.risk_scores: Dict[str, np.ndarray] = {}       # ntype → (N,)
        self.cascade_reach: Dict[str, np.ndarray] = {}     # risk_type → (T, O)
        self.path_scores: Dict[Tuple[str, str, str], np.ndarray] = {}
        self.impact_severity: Optional[np.ndarray] = None  # (F,)
        self.substitution_sim: Optional[np.ndarray] = None # (S, S)
        self._load()

    def _load(self):
        p = self.pred_dir

        # Risk scores
        for f in p.glob("risk_scores_*.npy"):
            ntype = f.stem.replace("risk_scores_", "")
            self.risk_scores[ntype] = np.load(f).squeeze()

        # Cascade reach
        for f in p.glob("cascade_reach_*.npy"):
            rt = f.stem.replace("cascade_reach_", "")
            self.cascade_reach[rt] = np.load(f)

        # Cascade path edge scores
        for f in p.glob("path_scores_*.npy"):
            parts = f.stem.replace("path_scores_", "").split("__")
            if len(parts) == 3:
                self.path_scores[tuple(parts)] = np.load(f).squeeze()

        # Impact severity
        sev = p / "impact_severity.npy"
        if sev.exists():
            self.impact_severity = np.load(sev).squeeze()

        # Substitution similarity
        sim = p / "substitution_similarity.npy"
        if sim.exists():
            self.substitution_sim = np.load(sim)

        counts = (f"{len(self.risk_scores)} risk, "
                  f"{len(self.cascade_reach)} reach, "
                  f"{len(self.path_scores)} path, "
                  f"sev={'✓' if self.impact_severity is not None else '✗'}, "
                  f"sub={'✓' if self.substitution_sim is not None else '✗'}")
        print(f"  Predictions loaded: {counts}")


# ══════════════════════════════════════════════════════════════════════════════
#  SERIALIZER
# ══════════════════════════════════════════════════════════════════════════════

class PredictionSerializer:
    """
    Converts raw prediction arrays into structured context blocks.

    Two modes:
      1. Trigger query  — given a specific trigger node, assemble all 5
         objectives into a unified disruption scenario.
      2. Global summary  — top-N riskiest entities across all objectives.
    """

    def __init__(self, pred_dir: str, hin_dir: str, graph_path: Optional[str] = None):
        self.reg = NodeRegistry(hin_dir)
        self.preds = PredictionStore(pred_dir)
        self.graph = None
        if graph_path and Path(graph_path).exists():
            import torch
            self.graph = torch.load(graph_path, map_location="cpu",
                                     weights_only=False)
            print(f"  Graph loaded: {len(self.graph.node_types)} node types, "
                  f"{len(self.graph.edge_types)} edge types")

    # ── Trigger-centric query ────────────────────────────────────────────

    def serialize_trigger(self, trigger_type: str, trigger_idx: int,
                          top_k: int = 10) -> dict:
        """
        Build a complete disruption scenario for one trigger node.

        Returns a dict with keys: trigger, risk_scores, cascade_reach,
        cascade_path_top_edges, impact_severity, substitutions.
        """
        trigger_name = self.reg.name(trigger_type, trigger_idx)
        result = {
            "trigger": {
                "type": trigger_type,
                "index": int(trigger_idx),
                "name": trigger_name,
            },
        }

        # ── 1. Risk scores across target types ──────────────────────────
        risk_block = {}
        for nt in sorted(TARGET_NODE_TYPES):
            scores = self.preds.risk_scores.get(nt)
            if scores is None:
                continue
            k = min(top_k, len(scores))
            top_idx = np.argsort(scores)[-k:][::-1]
            risk_block[nt] = [
                {"idx": int(i), "name": self.reg.name(nt, i),
                 "risk": round(float(scores[i]), 4)}
                for i in top_idx
            ]
        result["risk_scores"] = risk_block

        # ── 2. Cascade reach for this trigger ───────────────────────────
        reach_arr = self.preds.cascade_reach.get(trigger_type)
        if reach_arr is not None and trigger_idx < reach_arr.shape[0]:
            row = reach_arr[trigger_idx]
            n_affected = int((row > 0.1).sum())
            k = min(top_k, len(row))
            top_oems = np.argsort(row)[-k:][::-1]
            result["cascade_reach"] = {
                "oems_affected_above_0.1": n_affected,
                "total_oems": int(row.shape[0]),
                "total_reach_score": round(float(row.sum()), 4),
                "top_oems": [
                    {"idx": int(i), "name": self.reg.name("OEM", i),
                     "reach_score": round(float(row[i]), 4)}
                    for i in top_oems if row[i] > 0.01
                ],
            }

        # ── 3. Cascade path — top activated edges from this trigger ─────
        # We find edges whose source type == trigger_type and source idx == trigger_idx,
        # plus highly-activated downstream edges.
        path_edges = self._collect_path_edges(trigger_type, trigger_idx, top_k)
        if path_edges:
            result["cascade_path_top_edges"] = path_edges

        # ── 4. Impact severity — top financial impacts ──────────────────
        if self.preds.impact_severity is not None:
            sev = self.preds.impact_severity
            k = min(top_k, len(sev))
            top_idx = np.argsort(sev)[-k:][::-1]
            result["impact_severity"] = {
                "distribution": {
                    "min": round(float(sev.min()), 4),
                    "mean": round(float(sev.mean()), 4),
                    "max": round(float(sev.max()), 4),
                },
                "top_nodes": [
                    {"idx": int(i),
                     "name": self.reg.name("FinancialImpact", i),
                     "severity": round(float(sev[i]), 4)}
                    for i in top_idx
                ],
            }

        # ── 5. Substitution — for high-risk suppliers ───────────────────
        result["substitutions"] = self._build_substitutions(top_k)

        return result

    def _collect_path_edges(self, trigger_type: str, trigger_idx: int,
                            top_k: int) -> list:
        """
        Collect the highest-scoring edges originating from the trigger,
        plus globally top-activated edges for context.
        """
        if not self.graph:
            return []

        edges_from_trigger = []
        global_top = []

        for (s, r, d), scores in self.preds.path_scores.items():
            if s != trigger_type and d != trigger_type:
                # Still collect globally top edges
                if len(scores) > 0:
                    best_i = int(np.argmax(scores))
                    global_top.append((float(scores[best_i]), s, r, d, best_i))
                continue

            # Find edges where src == trigger_idx
            edge_key = (s, r, d)
            if edge_key in self.graph.edge_types:
                ei = self.graph[s, r, d].edge_index
                for e_idx in range(ei.size(1)):
                    src_i = int(ei[0, e_idx])
                    dst_i = int(ei[1, e_idx])
                    if s == trigger_type and src_i == trigger_idx:
                        edges_from_trigger.append({
                            "edge": f"{self.reg.name(s, src_i)} —[{r}]→ "
                                    f"{self.reg.name(d, dst_i)}",
                            "score": round(float(scores[e_idx]), 4)
                                     if e_idx < len(scores) else None,
                        })

        # Sort by score descending
        edges_from_trigger.sort(key=lambda x: x.get("score") or 0, reverse=True)

        # If we found direct edges, return those; else fall back to global top
        if edges_from_trigger:
            return edges_from_trigger[:top_k]

        # Global top as fallback context
        global_top.sort(reverse=True)
        return [
            {"edge": f"{self.reg.name(s, bi)} —[{r}]→ {self.reg.name(d, bi)}",
             "score": round(sc, 4), "note": "global top (no direct trigger edges found)"}
            for sc, s, r, d, bi in global_top[:top_k]
        ]

    def _build_substitutions(self, top_k: int) -> list:
        """For the top-risk suppliers, find their best substitutes."""
        sim = self.preds.substitution_sim
        risk = self.preds.risk_scores.get("Supplier")
        if sim is None:
            return []

        # Pick suppliers to showcase: highest risk, or first N
        if risk is not None:
            showcase = np.argsort(risk)[-min(top_k, len(risk)):][::-1]
        else:
            showcase = list(range(min(top_k, sim.shape[0])))

        subs = []
        for si in showcase:
            row = sim[si].copy()
            row[si] = -999  # exclude self
            top3 = np.argsort(row)[-3:][::-1]
            subs.append({
                "supplier": {
                    "idx": int(si),
                    "name": self.reg.name("Supplier", si),
                    "risk": round(float(risk[si]), 4) if risk is not None else None,
                },
                "substitutes": [
                    {"idx": int(j), "name": self.reg.name("Supplier", j),
                     "similarity": round(float(row[j]), 4)}
                    for j in top3 if row[j] > -999
                ],
            })
        return subs

    # ── Global summary ───────────────────────────────────────────────────

    def serialize_global(self, top_k: int = 10) -> dict:
        """Top-N riskiest entities across all objectives — no trigger focus."""
        result = {"mode": "global_summary", "top_k": top_k}

        # Risk scores
        risk_block = {}
        for nt in sorted(TARGET_NODE_TYPES):
            scores = self.preds.risk_scores.get(nt)
            if scores is None:
                continue
            k = min(top_k, len(scores))
            top_idx = np.argsort(scores)[-k:][::-1]
            risk_block[nt] = [
                {"idx": int(i), "name": self.reg.name(nt, i),
                 "risk": round(float(scores[i]), 4)}
                for i in top_idx
            ]
        result["risk_scores"] = risk_block

        # Most impactful triggers per risk type
        reach_block = {}
        for rt, arr in self.preds.cascade_reach.items():
            impact = arr.sum(axis=1)
            k = min(5, len(impact))
            top_t = np.argsort(impact)[-k:][::-1]
            reach_block[rt] = [
                {"idx": int(i), "name": self.reg.name(rt, i),
                 "total_reach": round(float(impact[i]), 4),
                 "oems_hit": int((arr[i] > 0.1).sum())}
                for i in top_t
            ]
        result["top_triggers"] = reach_block

        # Severity
        if self.preds.impact_severity is not None:
            sev = self.preds.impact_severity
            k = min(top_k, len(sev))
            top_idx = np.argsort(sev)[-k:][::-1]
            result["impact_severity"] = [
                {"idx": int(i), "name": self.reg.name("FinancialImpact", i),
                 "severity": round(float(sev[i]), 4)}
                for i in top_idx
            ]

        # Substitutions
        result["substitutions"] = self._build_substitutions(top_k=5)

        return result

    # ── Pretty text rendering ────────────────────────────────────────────

    @staticmethod
    def to_text(data: dict) -> str:
        """Convert serialized dict into the human-readable context block."""
        lines = []

        # Header
        if "trigger" in data:
            t = data["trigger"]
            lines.append(f"═══ CASCADE DISRUPTION SCENARIO ═══")
            lines.append(f"Trigger: {t['name']}  ({t['type']} #{t['index']})")
        else:
            lines.append(f"═══ GLOBAL RISK SUMMARY (top {data.get('top_k', '?')}) ═══")

        # Risk scores
        if "risk_scores" in data:
            lines.append(f"\n── Risk Scores ──")
            for nt, entries in data["risk_scores"].items():
                ranked = ", ".join(f"{e['name']} ({e['risk']:.3f})" for e in entries[:5])
                lines.append(f"  {nt}: {ranked}")

        # Cascade reach
        if "cascade_reach" in data:
            cr = data["cascade_reach"]
            lines.append(f"\n── Cascade Reach ──")
            lines.append(f"  {cr['oems_affected_above_0.1']} of "
                         f"{cr['total_oems']} OEMs affected "
                         f"(total reach = {cr['total_reach_score']:.3f})")
            if cr.get("top_oems"):
                top = ", ".join(f"{o['name']} ({o['reach_score']:.3f})"
                                for o in cr["top_oems"][:5])
                lines.append(f"  Strongest: {top}")

        # Top triggers (global mode)
        if "top_triggers" in data:
            lines.append(f"\n── Most Impactful Triggers ──")
            for rt, entries in data["top_triggers"].items():
                lines.append(f"  {rt}:")
                for e in entries[:3]:
                    lines.append(f"    {e['name']}: reach={e['total_reach']:.3f}, "
                                 f"{e['oems_hit']} OEMs hit")

        # Cascade path
        if "cascade_path_top_edges" in data:
            lines.append(f"\n── Cascade Path (top activated edges) ──")
            for e in data["cascade_path_top_edges"][:7]:
                score_str = f" [{e['score']:.3f}]" if e.get("score") is not None else ""
                lines.append(f"  {e['edge']}{score_str}")

        # Impact severity
        if "impact_severity" in data:
            sev = data["impact_severity"]
            if isinstance(sev, dict) and "top_nodes" in sev:
                lines.append(f"\n── Impact Severity ──")
                d = sev["distribution"]
                lines.append(f"  Range: {d['min']:.3f} – {d['max']:.3f} "
                             f"(mean {d['mean']:.3f})")
                for n in sev["top_nodes"][:5]:
                    lines.append(f"  {n['name']}: {n['severity']:.3f}")
            elif isinstance(sev, list):
                lines.append(f"\n── Impact Severity ──")
                for n in sev[:5]:
                    lines.append(f"  {n['name']}: {n['severity']:.3f}")

        # Substitutions
        if data.get("substitutions"):
            lines.append(f"\n── Supplier Substitutions ──")
            for s in data["substitutions"][:5]:
                sup = s["supplier"]
                risk_str = f"  risk={sup['risk']:.3f}" if sup.get("risk") else ""
                subs = ", ".join(f"{x['name']} ({x['similarity']:.2f})"
                                 for x in s["substitutes"])
                lines.append(f"  {sup['name']}{risk_str}")
                lines.append(f"    → {subs}")

        return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Serialize CASCADE GNN predictions into structured context blocks")
    parser.add_argument("--pred-dir", default="gnn_outputs/predictions",
                        help="Directory with saved .npy predictions")
    parser.add_argument("--hin-dir", default="hin_graph_out",
                        help="HIN directory containing nodes/node_registry.json")
    parser.add_argument("--graph", default="augmented_graph/augmented_hetero_graph.pt",
                        help="Path to augmented heterogeneous graph (.pt)")

    # Query mode
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--trigger-name", type=str,
                      help="Search for trigger by name substring")
    mode.add_argument("--trigger-idx", type=int,
                      help="Direct trigger local index (requires --trigger-type)")
    mode.add_argument("--global-summary", action="store_true",
                      help="Global top-N summary across all objectives")

    parser.add_argument("--trigger-type", type=str, default=None,
                        choices=sorted(RISK_NODE_TYPES),
                        help="Node type for --trigger-idx mode")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--json", action="store_true",
                        help="Output raw JSON instead of formatted text")
    parser.add_argument("--output", type=str, default=None,
                        help="Save output to file")
    args = parser.parse_args()

    # Build serializer
    ser = PredictionSerializer(args.pred_dir, args.hin_dir, args.graph)

    # Dispatch
    if args.global_summary:
        data = ser.serialize_global(top_k=args.top_k)

    elif args.trigger_name:
        # Search for matching triggers
        matches = []
        for rt in sorted(RISK_NODE_TYPES):
            matches.extend(ser.reg.search(args.trigger_name, ntype_filter=rt))
        if not matches:
            # Also search all node types
            matches = ser.reg.search(args.trigger_name)

        if not matches:
            print(f"❌ No nodes matching '{args.trigger_name}' found.")
            return
        if len(matches) > 1:
            print(f"Found {len(matches)} matches:")
            for nt, idx, nm in matches:
                print(f"  {nt} #{idx}: {nm}")
            print(f"\nUsing first match: {matches[0][2]}")

        nt, idx, nm = matches[0]
        data = ser.serialize_trigger(nt, idx, top_k=args.top_k)

    elif args.trigger_idx is not None:
        if not args.trigger_type:
            parser.error("--trigger-idx requires --trigger-type")
        data = ser.serialize_trigger(args.trigger_type, args.trigger_idx,
                                     top_k=args.top_k)

    # Output
    if args.json:
        out = json.dumps(data, indent=2, ensure_ascii=False)
    else:
        out = PredictionSerializer.to_text(data)

    print("\n" + out)

    if args.output:
        Path(args.output).write_text(out, encoding="utf-8")
        print(f"\n  Saved to {args.output}")


if __name__ == "__main__":
    main()