import json
import csv
import time
import os
import re
import sys
from pathlib import Path
from collections import Counter
from datetime import datetime
import google.generativeai as genai

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIG  —  only section you need to edit
# ══════════════════════════════════════════════════════════════════════════════
GEMINI_API_KEY  = "AIzaSyCQ510fDlIZ6tI6R1nzI5KTR3hdAIMOVPc"
GEMINI_MODEL    = "gemini-2.5-flash"   # or "gemini-1.5-pro" for higher accuracy
INPUT_FILE      = "automobile_supply_chain.jsonl"
OUTPUT_DIR      = Path("hin_output")
MAX_RECORDS     = None    # None = all 886 rows; e.g. 20 for a quick test
SLEEP_BETWEEN   = 1.0     # seconds between Gemini API calls
MIN_CONFIDENCE  = 0.5     # edges below this go to violations file
RETRY_ATTEMPTS  = 3       # how many times to retry on API error
RETRY_DELAY     = 5.0     # base wait (seconds) before each retry
# ── Reverse-edge settings ─────────────────────────────────────────────────────
GENERATE_REVERSE_EDGES = True   # set False to skip reverse-edge generation
FAN_IN_THRESHOLD       = 20     # flag rev-edges whose target gains >N in-edges
# ══════════════════════════════════════════════════════════════════════════════

OUTPUT_DIR.mkdir(exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
#  CHECKPOINT  PATHS
# ─────────────────────────────────────────────────────────────────────────────
CHECKPOINT_FILE     = OUTPUT_DIR / "checkpoint.json"
NODES_FILE          = OUTPUT_DIR / "hin_nodes.csv"
EDGES_FILE          = OUTPUT_DIR / "hin_edges.csv"
VIOLATIONS_FILE     = OUTPUT_DIR / "hin_schema_violations.csv"
LOG_FILE            = OUTPUT_DIR / "hin_mapping_log.jsonl"
REPORT_FILE         = OUTPUT_DIR / "hin_summary_report.txt"

# ══════════════════════════════════════════════════════════════════════════════
#  SCHEMA DEFINITION
# ══════════════════════════════════════════════════════════════════════════════

LAYER1_RELATIONS = [
    ("SUPPLIES",            "Supplier",      "OEM"),
    ("SUPPLIES",            "Supplier",      "Supplier"),
    ("PRODUCES",            "Supplier",      "Component"),
    ("REQUIRES",            "Component",     "RawMaterial"),
    ("SOURCES_MATERIAL",    "Supplier",      "RawMaterial"),
    ("DEPENDS_ON",          "OEM",           "Supplier"),
    ("MANUFACTURES",        "OEM",           "Component"),
]

LAYER2_RELATIONS = [
    ("LOCATED_IN",          "Facility",      "Region"),
    ("LOCATED_IN",          "LogisticsNode", "Region"),
    ("OWNS",                "Supplier",      "Facility"),
    ("OWNS",                "OEM",           "Facility"),
    ("OWNED_BY",            "Facility",      "Supplier"),
    ("OWNED_BY",            "Facility",      "OEM"),
    ("SHIPS_VIA",           "Supplier",      "LogisticsNode"),
    ("SHIPS_VIA",           "OEM",           "LogisticsNode"),
    ("CONNECTS_TO",         "LogisticsNode", "LogisticsNode"),
]

LAYER3_RELATIONS = [
    ("AFFECTS",             "RiskEvent",     "Facility"),
    ("AFFECTS",             "RiskEvent",     "Supplier"),
    ("AFFECTS",             "RiskEvent",     "OEM"),
    ("DISRUPTS",            "RiskEvent",     "LogisticsNode"),
    ("OCCURS_IN",           "RiskEvent",     "Region"),
    ("IMPACTS",             "PolicyEvent",   "RawMaterial"),
    ("RESTRICTS",           "PolicyEvent",   "Supplier"),
    ("RESTRICTS",           "PolicyEvent",   "OEM"),
    ("ENACTED_IN",          "PolicyEvent",   "Region"),
    ("COLLAPSES",           "BankruptcyEvent","Supplier"),
    ("FILED_BY",            "BankruptcyEvent","Supplier"),
]

LAYER4_RELATIONS = [
    ("REPORTS",             "Supplier",      "FinancialImpact"),
    ("REPORTS",             "OEM",           "FinancialImpact"),
    ("ATTRIBUTED_TO",       "FinancialImpact","RiskEvent"),
    ("ATTRIBUTED_TO",       "FinancialImpact","PolicyEvent"),
    ("ATTRIBUTED_TO",       "FinancialImpact","BankruptcyEvent"),
    ("AFFECTS_FINANCIALLY", "FinancialImpact","OEM"),
    ("AFFECTS_FINANCIALLY", "FinancialImpact","Supplier"),
]

CROSS_LAYER_RELATIONS = [
    # Physical ↔ Geographic
    ("OPERATES_IN",         "Supplier",      "Region"),
    ("OPERATES_IN",         "OEM",           "Region"),
    ("PRODUCES_AT",         "Supplier",      "Facility"),
    ("PRODUCED_AT",         "Component",     "Facility"),
    ("EXTRACTED_IN",        "RawMaterial",   "Region"),
    # Geographic ↔ Risk
    ("DAMAGES",             "RiskEvent",     "Facility"),
    ("DISRUPTS_ROUTE",      "RiskEvent",     "LogisticsNode"),
    ("TRIGGERED_IN",        "RiskEvent",     "Region"),
    # Physical ↔ Risk
    ("HALTS_SUPPLY_OF",     "RiskEvent",     "Component"),
    ("RESTRICTS_MATERIAL",  "PolicyEvent",   "RawMaterial"),
    ("ELIMINATES_SUPPLIER", "BankruptcyEvent","Supplier"),
    # Risk ↔ Financial
    ("TRIGGERS",            "RiskEvent",     "FinancialImpact"),
    ("TRIGGERS",            "PolicyEvent",   "FinancialImpact"),
    ("CAUSES",              "BankruptcyEvent","FinancialImpact"),
    # Physical ↔ Financial
    ("INCURS",              "Supplier",      "FinancialImpact"),
    ("INCURS",              "OEM",           "FinancialImpact"),
    # Financial → Risk  (feedback loop)
    ("LEADS_TO_BANKRUPTCY", "FinancialImpact","BankruptcyEvent"),
]

RELATION_SCHEMA = (
    LAYER1_RELATIONS + LAYER2_RELATIONS +
    LAYER3_RELATIONS + LAYER4_RELATIONS +
    CROSS_LAYER_RELATIONS
)

VALID_TRIPLETS: set[tuple] = {
    (src, rel, tgt) for rel, src, tgt in RELATION_SCHEMA
}

ENTITY_TYPES = {
    "OEM", "Supplier", "Component", "RawMaterial",
    "Region", "Facility", "LogisticsNode",
    "RiskEvent", "PolicyEvent", "BankruptcyEvent",
    "FinancialImpact",
}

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
#  REVERSE EDGE RULES
#
#  Rule 1 — SKIP  : semantic inverse already exists as a named relation.
#                   Adding rev_ would produce duplicate signal in the GNN.
#                   Each entry is a frozenset({fwd_relation, inverse_relation}).
#
#  Rule 2 — CYCLE : the relation participates in a feedback loop.
#                   We still generate the reverse edge but tag it is_cycle=True
#                   so downstream GNN code can apply relation-specific
#                   normalisation (e.g. R-GCN symmetric normalisation) and
#                   avoid over-smoothing.
#
#  Rule 3 — ADD   : everything else. Pure directional edge with no named
#                   inverse in the schema. Safe to reverse; prefixed rev_.
# ══════════════════════════════════════════════════════════════════════════════

# Pairs that are already semantic inverses of each other in the schema.
# Use frozensets so order does not matter during lookup.
SEMANTIC_INVERSE_PAIRS: list[frozenset] = [
    frozenset({"OWNS",        "OWNED_BY"}),          # Supplier/OEM ↔ Facility
    frozenset({"PRODUCES",    "PRODUCED_AT"}),        # Supplier ↔ Component (L1)
    frozenset({"PRODUCES_AT", "PRODUCED_AT"}),        # Supplier ↔ Component (cross-layer)
]

# Flat set of all relation names that already have a named inverse — used for
# O(1) membership check in should_reverse().
_ALREADY_BIDIRECTIONAL: set[str] = {r for pair in SEMANTIC_INVERSE_PAIRS for r in pair}

# Relations that form feedback / cycle paths in the graph.
# We reverse these but tag them so the GNN can handle them carefully.
CYCLE_RELATIONS: set[str] = {
    "LEADS_TO_BANKRUPTCY",   # FinancialImpact → BankruptcyEvent → FinancialImpact
    "CAUSES",                # BankruptcyEvent → FinancialImpact (feeds back)
    "TRIGGERS",              # RiskEvent/PolicyEvent → FinancialImpact (can feed back)
}

# Relations where reversal creates a very high fan-in at the target node
# (e.g. every RiskEvent in a Region reverse-points to that Region).
# We still generate these but flag needs_degree_norm=True.
HIGH_FANIN_RELATIONS: set[str] = {
    "OCCURS_IN",       # many RiskEvents → one Region
    "ENACTED_IN",      # many PolicyEvents → one Region
    "TRIGGERED_IN",    # many RiskEvents → one Region
    "LOCATED_IN",      # many Facilities/LogisticsNodes → one Region
    "OPERATES_IN",     # many Suppliers/OEMs → one Region
    "EXTRACTED_IN",    # many RawMaterials → one Region
}


def should_reverse(relation: str) -> tuple[bool, bool, bool]:
    """
    Evaluate whether a forward edge relation should get a rev_ counterpart.

    Returns
    -------
    (do_reverse, is_cycle, needs_degree_norm)
        do_reverse        — False means skip entirely (semantic inverse exists)
        is_cycle          — True means tag the reverse edge is_cycle=True
        needs_degree_norm — True means tag the reverse edge needs_degree_norm=True
    """
    if relation in _ALREADY_BIDIRECTIONAL:
        return False, False, False          # Rule 1: skip — inverse already named

    is_cycle          = relation in CYCLE_RELATIONS
    needs_degree_norm = relation in HIGH_FANIN_RELATIONS
    return True, is_cycle, needs_degree_norm  # Rule 2 or Rule 3: add rev_


def make_reverse_edge(fwd: dict, is_cycle: bool, needs_degree_norm: bool) -> dict:
    """
    Build a reverse-edge row from a forward edge dict.

    The reverse edge swaps source ↔ target, prefixes the relation with
    'rev_', and carries the same confidence / evidence as the original.
    Two extra columns are written for GNN downstream use:
        is_reverse        = True  (always)
        is_cycle          = True  if the relation is in CYCLE_RELATIONS
        needs_degree_norm = True  if the target will have very high in-degree
    """
    rev_layer_bridge = _flip_layer_bridge(fwd.get("layer_bridge", ""))
    return {
        "source_node_id":    fwd["target_node_id"],
        "source_text":       fwd["target_text"],
        "source_type":       fwd["target_type"],
        "source_layer":      fwd["target_layer"],
        "relation":          f"rev_{fwd['relation']}",
        "target_node_id":    fwd["source_node_id"],
        "target_text":       fwd["source_text"],
        "target_type":       fwd["source_type"],
        "target_layer":      fwd["source_layer"],
        "layer_bridge":      rev_layer_bridge,
        "evidence":          fwd.get("evidence", ""),
        "confidence":        fwd.get("confidence", ""),
        "doc_id":            fwd.get("doc_id", ""),
        "is_reverse":        True,
        "is_cycle":          is_cycle,
        "needs_degree_norm": needs_degree_norm,
    }


def _flip_layer_bridge(bridge: str) -> str:
    """
    Flip the layer_bridge label for the reverse edge.
    'L1-L3' becomes 'L3-L1'.  'within-L2' stays 'within-L2'.
    """
    if bridge.startswith("within-"):
        return bridge
    parts = bridge.split("-")
    if len(parts) == 2:
        return f"{parts[1]}-{parts[0]}"
    return bridge

# ── Schema text for prompt ─────────────────────────────────────────────────
def build_schema_text() -> str:
    sections = {
        "LAYER 1 — Physical Supply Chain":          LAYER1_RELATIONS,
        "LAYER 2 — Geographic & Infrastructure":    LAYER2_RELATIONS,
        "LAYER 3 — Risk":                           LAYER3_RELATIONS,
        "LAYER 4 — Financial":                      LAYER4_RELATIONS,
        "CROSS-LAYER BRIDGES":                      CROSS_LAYER_RELATIONS,
    }
    lines = []
    for header, rels in sections.items():
        lines.append(f"\n  [{header}]")
        for rel, src, tgt in rels:
            lines.append(f"    ({src}) --[{rel}]--> ({tgt})")
    return "\n".join(lines)

RELATION_SCHEMA_TEXT = build_schema_text()
SYSTEM_PROMPT = f"""
You are a supply-chain knowledge-graph expert specializing in
Heterogeneous Information Networks (HIN) for automotive supply chains.

Your task: extract EVERY typed, directional relation from the given text
that can be mapped to the HIN schema below.
MISSING A VALID RELATION IS A CRITICAL ERROR. Err on the side of inclusion.

════════════════════════════════════════
ENTITY TYPES (11 total)
════════════════════════════════════════
{", ".join(sorted(ENTITY_TYPES))}

════════════════════════════════════════
RELATION SCHEMA  (source --[RELATION]--> target)
════════════════════════════════════════
{RELATION_SCHEMA_TEXT}

════════════════════════════════════════
EXTRACTION RULES
════════════════════════════════════════
1. Use ONLY entity texts that appear in the input "entities" list.
   Do NOT invent new entities.

2. Extract relations that are EXPLICITLY stated OR STRONGLY IMPLICIT.
   "Strongly implicit" means: if a domain expert reading the sentence
   would immediately infer the relation, extract it even if the exact
   relation word is absent.

3. MANDATORY 4-PASS CHECKLIST — work through all four passes before
   producing output. Do NOT skip a pass because the text seems short.

   PASS 1 — PHYSICAL CHAIN (Layer 1):
   For every Supplier/OEM pair: check SUPPLIES, DEPENDS_ON.
   For every Supplier+Component pair: check PRODUCES.
   For every Component+RawMaterial pair: check REQUIRES.
   For every Supplier+RawMaterial pair: check SOURCES_MATERIAL.
   Trace the chain ALL THE WAY UPSTREAM to every Tier-N supplier
   and every RawMaterial in the entities list, no matter how many
   hops away. Do not stop at Tier-1.

   PASS 2 — GEOGRAPHIC ANCHOR (Layer 2 + cross-layer):
   For EVERY Region entity: it MUST connect to at least one other entity.
   Check: RawMaterial → EXTRACTED_IN → Region
          Supplier/OEM → OPERATES_IN → Region
          RiskEvent → OCCURS_IN / TRIGGERED_IN → Region
          Facility → LOCATED_IN → Region
   If a Region appears in the entities list with zero edges after this
   pass, you have made an error — re-read the text and connect it.

   PASS 3 — RISK PROPAGATION (Layer 3 + cross-layer):
   For every RiskEvent/PolicyEvent/BankruptcyEvent:
   Check AFFECTS (→ Supplier/OEM/Facility), DISRUPTS (→ LogisticsNode),
   HALTS_SUPPLY_OF (→ Component), OCCURS_IN/TRIGGERED_IN (→ Region),
   TRIGGERS (→ FinancialImpact), DAMAGES (→ Facility).

   PASS 4 — FINANCIAL IMPACT (Layer 4 + cross-layer):
   For every FinancialImpact: check REPORTS (Supplier/OEM → FinancialImpact),
   ATTRIBUTED_TO (→ RiskEvent/PolicyEvent/BankruptcyEvent),
   AFFECTS_FINANCIALLY (→ OEM/Supplier), TRIGGERS/CAUSES (from risk entities).
   Also check implicit cost mentions: "increased shipping costs from [Region]"
   → the RiskEvent or disruption TRIGGERS that FinancialImpact.

4. CROSS-LAYER BRIDGE PRIORITIES — always extract these when the text
   supports them (explicit or strongly implicit):
   - RiskEvent disrupts delivery of a Component      → HALTS_SUPPLY_OF
   - RiskEvent hits a Facility or route              → DAMAGES / DISRUPTS_ROUTE
   - Supplier/OEM mentioned with a Region            → OPERATES_IN
   - RawMaterial sourced from a Region               → EXTRACTED_IN
   - Financial distress leading to bankruptcy        → LEADS_TO_BANKRUPTCY
   - RiskEvent or disruption causes financial cost   → TRIGGERS FinancialImpact

5. Output a JSON ARRAY of objects with EXACTLY these keys:
   {{
     "source_text"  : "exact text from entities list",
     "source_type"  : "entity type",
     "relation"     : "RELATION_NAME from schema",
     "target_text"  : "exact text from entities list",
     "target_type"  : "entity type",
     "layer_bridge" : "L1-L2" | "L1-L3" | "L1-L4" | "L2-L3" | "L3-L4" | "L4-L3" | "within-L1" | "within-L2" | "within-L3" | "within-L4",
     "evidence"     : "≤15 word phrase from text supporting this relation",
     "confidence"   : 0.0 to 1.0
   }}

6. Set layer_bridge:
   - "within-LX" if source and target are in the SAME layer
   - "LX-LY"     if they cross layers (source layer first, e.g. "L3-L1")

7. COMPLETENESS SELF-CHECK — before finalising your JSON output, verify:
   □ Every Supplier in the entities list has at least one SUPPLIES or
     PRODUCES or SOURCES_MATERIAL edge.
   □ Every RawMaterial has at least one REQUIRES or SOURCES_MATERIAL or
     EXTRACTED_IN edge.
   □ Every Region has at least one edge (EXTRACTED_IN, OPERATES_IN,
     OCCURS_IN, TRIGGERED_IN, ENACTED_IN, or LOCATED_IN).
   □ Every FinancialImpact has at least one ATTRIBUTED_TO edge pointing
     to a risk entity AND at least one REPORTS or INCURS edge from a
     Supplier or OEM.
   If any of these checks fail, go back and add the missing relations
   before outputting.

8. Output ONLY the JSON array. No markdown. No explanation. No extra keys.

9. Reject any relation whose (source_type, RELATION, target_type) triplet
   is NOT in the schema above.
"""


def build_user_message(record: dict) -> str:
    """
    Build the user-turn message.  The checklist reminder at the end
    re-activates the 4-pass instruction right before Gemini starts
    generating, which measurably reduces omissions on long texts.
    """
    entity_list = json.dumps(record['entities'], indent=2)
    return (
        f"TEXT:\n{record['text']}\n\n"
        f"PRE-TAGGED ENTITIES:\n{entity_list}\n\n"
        f"DOC_ID: {record.get('id', 'unknown')}\n\n"
        "Work through the MANDATORY 4-PASS CHECKLIST, then run the "
        "COMPLETENESS SELF-CHECK, then output ALL valid HIN relations "
        "as a single JSON array.\n"
        "Remember: every Region entity must have at least one edge; "
        "every RawMaterial must appear in at least one REQUIRES or "
        "SOURCES_MATERIAL or EXTRACTED_IN relation; trace every "
        "upstream supplier chain to its terminus."
    )


# ══════════════════════════════════════════════════════════════════════════════
#  GEMINI CLIENT
# ══════════════════════════════════════════════════════════════════════════════
def init_gemini():
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel(
        model_name=GEMINI_MODEL,
        system_instruction=SYSTEM_PROMPT,
        generation_config=genai.types.GenerationConfig(
            temperature=0.0,
            response_mime_type="application/json",
        ),
    )
    print(f"✅ Gemini initialised → {GEMINI_MODEL}")
    return model


def call_gemini_with_retry(model, user_msg: str, doc_id: str) -> str | None:
    for attempt in range(1, RETRY_ATTEMPTS + 1):
        try:
            response = model.generate_content(user_msg)
            return response.text.strip()
        except Exception as e:
            err_str = str(e).lower()
            # Detect quota exhaustion explicitly
            if any(k in err_str for k in ("quota", "rate", "429", "resource exhausted")):
                print(f"\n  ⚠️  QUOTA / RATE-LIMIT hit on doc={doc_id}: {e}")
                print("  💾  Progress is saved. Update GEMINI_API_KEY and re-run to continue.")
                return None   # caller will detect None and stop gracefully
            wait = RETRY_DELAY * attempt
            print(f"\n    [RETRY {attempt}/{RETRY_ATTEMPTS}] doc={doc_id} err={e} — waiting {wait}s")
            if attempt < RETRY_ATTEMPTS:
                time.sleep(wait)
    return None


def parse_gemini_response(raw: str) -> list[dict]:
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw).strip()
    parsed = json.loads(raw)
    return parsed if isinstance(parsed, list) else []


def extract_relations(model, record: dict) -> tuple[list[dict], list[dict], bool]:
    """
    Returns:
        valid_rels    — passed schema + confidence check
        rejected_rels — failed either check
        quota_hit     — True if we should stop (quota exhausted)
    """
    user_msg = build_user_message(record)
    doc_id   = record.get("id", "unknown")

    raw = call_gemini_with_retry(model, user_msg, doc_id)
    if raw is None:
        return [], [], True   # ← signals quota hit / unrecoverable error

    try:
        relations = parse_gemini_response(raw)
    except json.JSONDecodeError as e:
        print(f"\n    [PARSE ERROR] doc={doc_id}: {e}")
        return [], [], False

    valid, rejected = [], []
    for rel in relations:
        src_type = rel.get("source_type", "")
        tgt_type = rel.get("target_type", "")
        relation = rel.get("relation", "")
        conf     = float(rel.get("confidence", 0.0))
        rel["doc_id"] = doc_id

        if (src_type, relation, tgt_type) not in VALID_TRIPLETS:
            rel["rejection_reason"] = f"schema_mismatch: ({src_type})-[{relation}]->({tgt_type})"
            rejected.append(rel)
        elif conf < MIN_CONFIDENCE:
            rel["rejection_reason"] = f"low_confidence: {conf}"
            rejected.append(rel)
        else:
            valid.append(rel)

    return valid, rejected, False


# ══════════════════════════════════════════════════════════════════════════════
#  CHECKPOINT  (save & load)
# ══════════════════════════════════════════════════════════════════════════════
def load_checkpoint() -> dict:
    """
    Returns a dict with:
      last_completed_index  — 0-based index of last successfully processed row
      processed_doc_ids     — set of doc_ids already done
    """
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["processed_doc_ids"] = set(data.get("processed_doc_ids", []))
        print(f"🔁  Checkpoint found — resuming after row {data['last_completed_index']} "
              f"({len(data['processed_doc_ids'])} docs already done)")
        return data
    return {"last_completed_index": -1, "processed_doc_ids": set()}


def save_checkpoint(last_index: int, processed_doc_ids: set):
    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as f:
        json.dump({
            "last_completed_index": last_index,
            "processed_doc_ids":    list(processed_doc_ids),
            "saved_at":             datetime.now().isoformat(),
        }, f, indent=2)


# ══════════════════════════════════════════════════════════════════════════════
#  INCREMENTAL CSV WRITERS
#  Append-safe: header is written only when file doesn't yet exist.
# ══════════════════════════════════════════════════════════════════════════════
NODE_FIELDS = [
    "node_id", "text", "type", "layer",
    "tier_level", "component_type", "severity", "risk_type",
    "start_date", "end_date", "region", "country",
]
EDGE_FIELDS = [
    "source_node_id", "source_text", "source_type", "source_layer",
    "relation",
    "target_node_id", "target_text", "target_type", "target_layer",
    "layer_bridge", "evidence", "confidence", "doc_id",
    # reverse-edge metadata (empty string for forward edges)
    "is_reverse", "is_cycle", "needs_degree_norm",
]
VIOLATION_FIELDS = [
    "doc_id", "source_text", "source_type", "relation",
    "target_text", "target_type", "confidence", "rejection_reason",
]


def append_csv(path: Path, fieldnames: list[str], rows: list[dict]):
    """Append rows to CSV; write header only if file is new/empty."""
    if not rows:
        return
    write_header = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def append_log(record_log: dict):
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record_log) + "\n")


# ══════════════════════════════════════════════════════════════════════════════
#  NODE REGISTRY — loaded from existing CSV at startup for deduplication
# ══════════════════════════════════════════════════════════════════════════════
def normalize(t: str) -> str:
    return t.strip().lower()

def make_node_key(ntype: str, ntext: str) -> str:
    return f"{ntype}::{normalize(ntext)}"


def load_existing_nodes() -> dict[str, dict]:
    """Load already-saved nodes so we don't write duplicates."""
    nodes = {}
    if NODES_FILE.exists() and NODES_FILE.stat().st_size > 0:
        with open(NODES_FILE, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                nodes[row["node_id"]] = row
        print(f"    Loaded {len(nodes)} existing nodes from disk")
    return nodes


def load_existing_edge_keys() -> set[tuple]:
    """
    Load already-saved edge triplets (forward AND reverse) to avoid
    duplicates on resume.
    """
    seen = set()
    if EDGES_FILE.exists() and EDGES_FILE.stat().st_size > 0:
        with open(EDGES_FILE, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                seen.add((row["source_node_id"], row["relation"], row["target_node_id"]))
        print(f"    Loaded {len(seen)} existing edge keys from disk (fwd + rev)")
    return seen


def register_node(nodes: dict, new_nodes_buffer: list, ent: dict) -> str:
    ntype = ent.get("label") or ent.get("type", "Unknown")
    ntext = ent.get("text", "")
    key   = make_node_key(ntype, ntext)
    if key not in nodes:
        node = {
            "node_id":        key,
            "text":           ntext,
            "type":           ntype,
            "layer":          LAYER_MAP.get(ntype, "Unknown"),
            "tier_level":     ent.get("tier_level", ""),
            "component_type": ent.get("component_type", ""),
            "severity":       ent.get("severity", ""),
            "risk_type":      ent.get("risk_type", ""),
            "start_date":     ent.get("start_date", ""),
            "end_date":       ent.get("end_date", ""),
            "region":         ent.get("region", ""),
            "country":        ent.get("country", ""),
        }
        nodes[key] = node
        new_nodes_buffer.append(node)
    return key


# ══════════════════════════════════════════════════════════════════════════════
#  SUMMARY REPORT
# ══════════════════════════════════════════════════════════════════════════════
def write_summary_report(total_records: int, elapsed: float):
    """Re-reads final CSV files and writes the summary report."""
    nodes_count = 0
    node_type_counts  = Counter()
    node_layer_counts = Counter()

    if NODES_FILE.exists():
        with open(NODES_FILE, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                nodes_count += 1
                node_type_counts[row["type"]] += 1
                node_layer_counts[row["layer"]] += 1

    fwd_count   = 0
    rev_count   = 0
    cycle_count = 0
    fanin_count = 0
    edge_rel_counts    = Counter()
    edge_bridge_counts = Counter()

    if EDGES_FILE.exists():
        with open(EDGES_FILE, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                edge_rel_counts[row["relation"]] += 1
                edge_bridge_counts[row.get("layer_bridge", "unknown")] += 1
                is_rev = row.get("is_reverse", "False") in (True, "True", "true")
                if is_rev:
                    rev_count += 1
                    if row.get("is_cycle", "False") in (True, "True", "true"):
                        cycle_count += 1
                    if row.get("needs_degree_norm", "False") in (True, "True", "true"):
                        fanin_count += 1
                else:
                    fwd_count += 1

    violations_count = 0
    if VIOLATIONS_FILE.exists():
        with open(VIOLATIONS_FILE, "r", encoding="utf-8") as f:
            violations_count = sum(1 for _ in csv.DictReader(f))

    lines = [
        "═" * 65,
        "  HIN RELATIONAL MAPPING — SUMMARY REPORT  (v4)",
        f"  Generated  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"  Model      : {GEMINI_MODEL}",
        "═" * 65,
        "",
        f"  Records processed       : {total_records}",
        f"  Processing time         : {elapsed:.1f}s",
        f"  Unique nodes            : {nodes_count}",
        f"  Forward edges           : {fwd_count}",
        f"  Reverse edges (rev_*)   : {rev_count}",
        f"    ↳ flagged is_cycle           : {cycle_count}",
        f"    ↳ flagged needs_degree_norm  : {fanin_count}",
        f"  Total edges             : {fwd_count + rev_count}",
        f"  Rejected edges          : {violations_count}",
        f"  Min confidence kept     : {MIN_CONFIDENCE}",
        "",
        "─" * 65,
        "  NODE COUNTS BY TYPE",
        "─" * 65,
    ]
    for t, c in node_type_counts.most_common():
        layer = LAYER_MAP.get(t, "?")
        lines.append(f"  {t:<22} {c:>5}   [{layer}]")

    lines += ["", "─" * 65, "  NODE COUNTS BY LAYER", "─" * 65]
    for lyr, c in sorted(node_layer_counts.items()):
        lines.append(f"  {lyr:<22} {c:>5}")

    lines += ["", "─" * 65, "  EDGE COUNTS BY RELATION", "─" * 65]
    for r, c in edge_rel_counts.most_common():
        lines.append(f"  {r:<30} {c:>5}")

    lines += ["", "─" * 65, "  EDGE COUNTS BY LAYER BRIDGE", "─" * 65]
    for b, c in edge_bridge_counts.most_common():
        lines.append(f"  {b:<30} {c:>5}")

    lines.append("═" * 65)
    report = "\n".join(lines)

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write(report)
    print("\n" + report)


# ══════════════════════════════════════════════════════════════════════════════
#  I/O HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def load_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue

def generate_reverse_edges():
    """
    Post-processing pass: read existing hin_edges.csv and append reverse
    edges for all applicable forward relations.  Safe to re-run — already-
    present rev_ triplets are skipped.
    """
    if not EDGES_FILE.exists() or EDGES_FILE.stat().st_size == 0:
        print("❌  hin_edges.csv not found or empty. Run full extraction first.")
        return

    print("\n🔄  Reverse-edge post-processor starting …")

    # ── Load all existing edges ───────────────────────────────────────────────
    existing_rows: list[dict] = []
    seen_triplets: set[tuple] = set()

    with open(EDGES_FILE, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            existing_rows.append(row)
            seen_triplets.add((row["source_node_id"], row["relation"], row["target_node_id"]))

    print(f"    Read {len(existing_rows)} existing edges  ({len(seen_triplets)} unique triplets)")

    # ── Generate missing reverse edges ───────────────────────────────────────
    # Build in-degree map for fan-in detection (post-reversal)
    # (count how many times each node would become a target of rev_ edges)
    candidate_target_counts: Counter = Counter()
    for row in existing_rows:
        if not row.get("is_reverse") in (True, "True", "true"):
            relation = row.get("relation", "")
            do_rev, _, _ = should_reverse(relation)
            if do_rev:
                candidate_target_counts[row["source_node_id"]] += 1

    new_rev_edges: list[dict] = []
    skipped_existing  = 0
    skipped_rule1     = 0
    cycle_count       = 0
    high_fanin_count  = 0

    for row in existing_rows:
        # Only reverse original forward edges — never re-reverse a rev_ edge
        if row.get("is_reverse") in (True, "True", "true"):
            continue
        if row.get("relation", "").startswith("rev_"):
            continue

        relation = row.get("relation", "")
        do_rev, is_cycle, needs_norm = should_reverse(relation)

        if not do_rev:
            skipped_rule1 += 1
            continue

        rev_triplet = (row["target_node_id"], f"rev_{relation}", row["source_node_id"])
        if rev_triplet in seen_triplets:
            skipped_existing += 1
            continue

        # Runtime fan-in check: if the source node (= future target of rev edge)
        # already has high candidate fan-in, flag it regardless of static set.
        if candidate_target_counts[row["source_node_id"]] > FAN_IN_THRESHOLD:
            needs_norm = True
            high_fanin_count += 1

        if is_cycle:
            cycle_count += 1

        # Build the reverse row with all EDGE_FIELDS present
        rev_row = {
            "source_node_id":    row["target_node_id"],
            "source_text":       row["target_text"],
            "source_type":       row["target_type"],
            "source_layer":      row["target_layer"],
            "relation":          f"rev_{relation}",
            "target_node_id":    row["source_node_id"],
            "target_text":       row["source_text"],
            "target_type":       row["source_type"],
            "target_layer":      row["source_layer"],
            "layer_bridge":      _flip_layer_bridge(row.get("layer_bridge", "")),
            "evidence":          row.get("evidence", ""),
            "confidence":        row.get("confidence", ""),
            "doc_id":            row.get("doc_id", ""),
            "is_reverse":        True,
            "is_cycle":          is_cycle,
            "needs_degree_norm": needs_norm,
        }
        new_rev_edges.append(rev_row)
        seen_triplets.add(rev_triplet)

    # ── Append to CSV ─────────────────────────────────────────────────────────
    if new_rev_edges:
        append_csv(EDGES_FILE, EDGE_FIELDS, new_rev_edges)
        print(f"\n✅  Reverse-edge post-processor complete:")
        print(f"    New rev_ edges written  : {len(new_rev_edges)}")
        print(f"    Already present (skip)  : {skipped_existing}")
        print(f"    Skipped (Rule 1 — named inverse exists) : {skipped_rule1}")
        print(f"    Flagged is_cycle=True   : {cycle_count}")
        print(f"    Flagged needs_degree_norm=True : {high_fanin_count}")
    else:
        print("\n✅  No new reverse edges to add — all already present.")

def ingest_single_document(raw_text: str, doc_id: str = None):
    '''
    Incremental ingestion: extract relations from ONE new document
    and append to existing hin_edges.csv + hin_nodes.csv.
    
    Returns: (new_edges: list[dict], new_nodes: list[dict])
    
    Called by incremental_pipeline.py for live query processing.
    '''
    import time as _time
    if doc_id is None:
        doc_id = f"inc_{int(_time.time())}"
    
    # Build a record in the same format the batch pipeline uses
    record = {
        "id":     doc_id,
        "text":   raw_text,
        "title":  raw_text[:100].replace("\\n", " "),
        "source": "incremental_input",
        "entities": [],                      # ← add this line
    }
    
    print(f"  Extracting relations from doc '{doc_id}' ({len(raw_text)} chars)...")
    
    # Reuse existing Gemini pipeline
    model = init_gemini()
    nodes = load_existing_nodes()
    existing_edge_keys = load_existing_edge_keys()
    
    # Extract relations via Gemini
    relations, violations, had_error = extract_relations(model, record)
    
    if had_error:
        print(f"  ⚠  Gemini extraction had errors for doc {doc_id}")
    
    print(f"  Raw relations extracted: {len(relations)}")
    
    new_edges = []
    new_nodes_buffer = []
    
    for rel in relations:
        # Register source and target nodes (deduplicates against existing)
        src_ent = {"type": rel["source_type"], "text": rel["source_text"]}
        dst_ent = {"type": rel["target_type"], "text": rel["target_text"]}
        register_node(nodes, new_nodes_buffer, src_ent)
        register_node(nodes, new_nodes_buffer, dst_ent)
        
        # Check for duplicate edges
        edge_key = (
            normalize(rel["source_type"]),
            normalize(rel["source_text"]),
            normalize(rel["relation"]),
            normalize(rel["target_type"]),
            normalize(rel["target_text"]),
        )
        if edge_key not in existing_edge_keys:
            new_edges.append(rel)
            existing_edge_keys.add(edge_key)
    
    # Append new edges to CSV
    edge_fields = [
        "doc_id", "source_type", "source_text",
        "relation", "target_type", "target_text",
        "confidence", "layer_bridge", "evidence",
    ]
    if new_edges:
        append_csv(OUTPUT_DIR / "hin_edges.csv", edge_fields, new_edges)
        print(f"  ✓ Appended {len(new_edges)} new edges to hin_edges.csv")
    
    # Append new nodes to CSV
    if new_nodes_buffer:
        node_fields = ["global_id", "node_type", "node_text",
                       "doc_ids", "first_doc_id"]
        append_csv(OUTPUT_DIR / "hin_nodes.csv", node_fields, new_nodes_buffer)
        print(f"  ✓ Registered {len(new_nodes_buffer)} new nodes")
    
    # Also update the node registry JSON (used by downstream scripts)
    reg_path = OUTPUT_DIR / "node_registry.json"
    if reg_path.exists() and new_nodes_buffer:
        with open(reg_path, encoding="utf-8") as f:
            registry = json.load(f)
        for node in new_nodes_buffer:
            gid = str(node["global_id"])
            registry[gid] = {
                "node_type": node["node_type"],
                "node_text": node["node_text"],
                "doc_ids":   node.get("doc_ids", doc_id),
            }
        with open(reg_path, "w", encoding="utf-8") as f:
            json.dump(registry, f, indent=2, ensure_ascii=False)
        print(f"  ✓ Updated node_registry.json (+{len(new_nodes_buffer)} entries)")
    
    print(f"  Summary: {len(new_edges)} new edges, "
          f"{len(new_nodes_buffer)} new nodes from doc '{doc_id}'")
    
    return new_edges, new_nodes_buffer

# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    # ── Validate config ───────────────────────────────────────────────────────
    if GEMINI_API_KEY == "YOUR_GEMINI_API_KEY_HERE":
        print("❌  Set GEMINI_API_KEY env variable or paste your key in CONFIG.")
        sys.exit(1)
    if not Path(INPUT_FILE).exists():
        print(f"❌  Input file not found: {INPUT_FILE}")
        sys.exit(1)

    print("=" * 65)
    print("  HIN RELATIONAL MAPPER v3  —  Automobile Supply Chain")
    print("=" * 65)

    # ── Load checkpoint ───────────────────────────────────────────────────────
    checkpoint          = load_checkpoint()
    last_done_index     = checkpoint["last_completed_index"]   # -1 = nothing done yet
    processed_doc_ids   = checkpoint["processed_doc_ids"]

    # ── Load existing nodes & edge keys from disk (resume-safe dedup) ─────────
    print("\n📂  Loading existing data from disk...")
    nodes         = load_existing_nodes()        # full node registry in memory
    seen_edge_keys= load_existing_edge_keys()    # triplet set for dedup

    # ── Init Gemini ───────────────────────────────────────────────────────────
    model = init_gemini()

    # ── Load all records, skip already-processed ──────────────────────────────
    all_records = list(load_jsonl(INPUT_FILE))
    if MAX_RECORDS:
        all_records = all_records[:MAX_RECORDS]

    # Skip rows up to and including last_done_index
    start_index  = last_done_index + 1
    pending      = all_records[start_index:]
    total_all    = len(all_records)
    total_pending= len(pending)

    print(f"\n📄  Total records   : {total_all}")
    print(f"    Already done    : {start_index}")
    print(f"    To process now  : {total_pending}")
    print(f"    Schema          : {len(RELATION_SCHEMA)} relation types")
    print(f"    Confidence min  : {MIN_CONFIDENCE}\n")

    if total_pending == 0:
        print("✅  All records already processed! Run write_summary_report manually if needed.")
        write_summary_report(total_all, 0)
        return

    start_time       = time.time()
    processed_this_run = 0
    quota_hit        = False

    # ── Main processing loop ──────────────────────────────────────────────────
    for i, record in enumerate(pending):
        global_index = start_index + i          # actual row number in full dataset
        doc_id       = record.get("id", f"doc_{global_index}")

        print(f"  [{global_index + 1:>4}/{total_all}] {doc_id:<14}", end="", flush=True)

        # ── Register entities as nodes ────────────────────────────────────────
        new_nodes_buffer: list[dict] = []
        for ent in record.get("entities", []):
            register_node(nodes, new_nodes_buffer, ent)

        # Flush new nodes immediately
        append_csv(NODES_FILE, NODE_FIELDS, new_nodes_buffer)

        # ── Extract relations via Gemini ───────────────────────────────────────
        valid_rels, rejected_rels, quota_hit = extract_relations(model, record)

        if quota_hit:
            # Save checkpoint up to previous row (this row was not completed)
            save_checkpoint(global_index - 1, processed_doc_ids)
            print(f"\n\n💾  Checkpoint saved at row {global_index} (0-based index {global_index - 1})")
            print("    Swap your API key and re-run — processing will continue from here.")
            break

        # ── Flush valid edges + reverse edges (dedup against already-seen) ──────
        new_edges_buffer: list[dict] = []
        rev_count = 0
        for rel in valid_rels:
            skey = make_node_key(rel.get("source_type", ""), rel.get("source_text", ""))
            tkey = make_node_key(rel.get("target_type", ""), rel.get("target_text", ""))
            triplet = (skey, rel.get("relation", ""), tkey)

            if triplet not in seen_edge_keys:
                seen_edge_keys.add(triplet)
                fwd_edge = {
                    "source_node_id":    skey,
                    "source_text":       rel.get("source_text", ""),
                    "source_type":       rel.get("source_type", ""),
                    "source_layer":      LAYER_MAP.get(rel.get("source_type", ""), ""),
                    "relation":          rel.get("relation", ""),
                    "target_node_id":    tkey,
                    "target_text":       rel.get("target_text", ""),
                    "target_type":       rel.get("target_type", ""),
                    "target_layer":      LAYER_MAP.get(rel.get("target_type", ""), ""),
                    "layer_bridge":      rel.get("layer_bridge", ""),
                    "evidence":          rel.get("evidence", ""),
                    "confidence":        rel.get("confidence", ""),
                    "doc_id":            doc_id,
                    "is_reverse":        False,
                    "is_cycle":          False,
                    "needs_degree_norm": False,
                }
                new_edges_buffer.append(fwd_edge)

                # ── Reverse-edge generation ───────────────────────────────────
                if GENERATE_REVERSE_EDGES:
                    do_rev, is_cycle, needs_norm = should_reverse(rel.get("relation", ""))
                    if do_rev:
                        rev_triplet = (tkey, f"rev_{rel.get('relation', '')}", skey)
                        if rev_triplet not in seen_edge_keys:
                            seen_edge_keys.add(rev_triplet)
                            new_edges_buffer.append(
                                make_reverse_edge(fwd_edge, is_cycle, needs_norm)
                            )
                            rev_count += 1

        append_csv(EDGES_FILE,     EDGE_FIELDS,      new_edges_buffer)
        append_csv(VIOLATIONS_FILE,VIOLATION_FIELDS, rejected_rels)
        append_log({"doc_id": doc_id, "valid": valid_rels, "rejected": rejected_rels})

        # ── Update checkpoint ─────────────────────────────────────────────────
        processed_doc_ids.add(doc_id)
        save_checkpoint(global_index, processed_doc_ids)

        processed_this_run += 1
        print(f" ✓ {len(valid_rels):>3} fwd  +{rev_count} rev  "
              f"✗ {len(rejected_rels):>2} rejected  "
              f"[checkpoint @ row {global_index + 1}]")

        time.sleep(SLEEP_BETWEEN)

    # ── Final summary ─────────────────────────────────────────────────────────
    elapsed = time.time() - start_time

    if not quota_hit:
        print(f"\n✅  All {total_pending} pending records processed in {elapsed:.1f}s")
        # Final checkpoint — mark everything done
        save_checkpoint(total_all - 1, processed_doc_ids)
        write_summary_report(total_all, elapsed)
    else:
        print(f"\n⏸   Stopped early after {processed_this_run} records ({elapsed:.1f}s).")
        print(f"    Rows saved so far: {start_index + processed_this_run}")
        print(f"    ➜  Update GEMINI_API_KEY in CONFIG (or env) and re-run.")


if __name__ == "__main__":
    if "--add-reverse-edges" in sys.argv:
        # Post-processing mode: patch an existing hin_edges.csv without
        # re-running Gemini.  Useful when upgrading from v3 → v4.
        generate_reverse_edges()
    else:
        main()