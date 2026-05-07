"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  CASCADE GNN — INCREMENTAL PIPELINE ORCHESTRATOR                            ║
║                                                                              ║
║  Takes a new blog/article → runs the full pipeline → risk report.          ║
║                                                                              ║
║  Usage:                                                                      ║
║    python incremental_pipeline.py --text "A major cyberattack has..."       ║
║    python incremental_pipeline.py --file news_article.txt                   ║
║    python incremental_pipeline.py --file blog.txt --inference-only          ║
║    python incremental_pipeline.py --file blog.txt --skip-rebuild            ║
║                                                                              ║
║  Flags:                                                                      ║
║    --inference-only   Skip relation extraction + graph rebuild;             ║
║                       just re-run inference + LLM on existing graph         ║
║    --skip-rebuild     Skip feature recomputation (use if only edges changed ║
║                       but no new node types appeared)                       ║
║    --no-qa            Don't enter interactive Q&A after report              ║
║    --backup           Backup existing outputs before modifying              ║
╚══════════════════════════════════════════════════════════════════════════════╝

PREREQUISITES:
  Before running this, you must add the ingest_single_document() function
  to relation.py (see instructions in the README or the modification guide).

  You also need a trained model checkpoint at gnn_outputs/best_model.pt.
"""

import sys
import os
import json
import shutil
import argparse
import subprocess
import time
from pathlib import Path
from datetime import datetime


# ══════════════════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════════════════

HIN_EDGES_CSV   = Path("hin_output/hin_edges.csv")
HIN_DIR         = "hin_graph_out"
FEATURES_DIR    = "node_features_out"
METAPATH_DIR    = "metapath_out"
AUGMENTED_DIR   = "augmented_graph"
GNN_OUTPUT_DIR  = "gnn_outputs"
CHECKPOINT      = "gnn_outputs/best_model.pt"
GRAPH_PATH      = "augmented_graph/augmented_hetero_graph.pt"
PRED_DIR        = "gnn_outputs/predictions"


# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def run_step(name: str, cmd: list, critical: bool = True) -> bool:
    """Run a subprocess step with timing and error handling."""
    print(f"\n{'━'*70}")
    print(f"  STEP: {name}")
    print(f"  CMD:  {' '.join(cmd)}")
    print(f"{'━'*70}")

    t0 = time.time()
    result = subprocess.run(cmd, capture_output=False)
    elapsed = time.time() - t0

    if result.returncode != 0:
        print(f"\n  ❌ {name} FAILED (exit code {result.returncode}) "
              f"after {elapsed:.1f}s")
        if critical:
            print("  This step is critical — pipeline cannot continue.")
            sys.exit(1)
        return False

    print(f"\n  ✓ {name} completed in {elapsed:.1f}s")
    return True


def backup_outputs(label: str):
    """Snapshot current pipeline outputs before modification."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = Path(f"backups/{label}_{ts}")
    backup_dir.mkdir(parents=True, exist_ok=True)

    for src in [HIN_EDGES_CSV, Path(HIN_DIR), Path(AUGMENTED_DIR), Path(PRED_DIR)]:
        if src.exists():
            dst = backup_dir / src.name
            if src.is_dir():
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(src, dst)
            print(f"  Backed up {src} → {dst}")

    print(f"  ✓ Backup saved to {backup_dir}")
    return backup_dir


def count_csv_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with open(path, encoding="utf-8") as f:
        return sum(1 for _ in f) - 1  # minus header


def extract_scenario_query(text: str) -> str:
    """
    Pull a short scenario description from the input text
    for use as the cascade_llm.py query.
    Heuristic: first sentence, or first 100 chars.
    """
    # Try first sentence
    for delim in [". ", "! ", "? ", "\n"]:
        if delim in text[:300]:
            return text[:text.index(delim) + 1].strip()
    return text[:150].strip()


# ══════════════════════════════════════════════════════════════════════════════
#  PIPELINE STEPS
# ══════════════════════════════════════════════════════════════════════════════

def step0_ingest_text(text: str, doc_id: str) -> Path:
    """
    Step 0: Save the raw text and append to JSONL corpus.
    Returns path to the saved text file.
    """
    print(f"\n{'━'*70}")
    print(f"  STEP 0: TEXT INGESTION")
    print(f"{'━'*70}")

    # Save standalone file for reference
    ingest_dir = Path("incremental_inputs")
    ingest_dir.mkdir(exist_ok=True)
    text_path = ingest_dir / f"{doc_id}.txt"
    text_path.write_text(text, encoding="utf-8")
    print(f"  Saved raw text → {text_path} ({len(text)} chars)")

    # Append to JSONL corpus
    jsonl_path = Path("automobile_supply_chain.jsonl")
    record = {
        "id": doc_id,
        "title": text[:100].replace("\n", " "),
        "text": text,
        "source": "incremental_input",
        "timestamp": datetime.now().isoformat(),
    }
    with open(jsonl_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"  Appended to {jsonl_path}")
    print(f"  ✓ Step 0 complete")

    return text_path


def step1_extract_relations(text: str, doc_id: str):
    """
    Step 1: Run relation extraction on the new document.

    This calls the ingest_single_document() function that must be
    added to relation.py. If it doesn't exist yet, falls back to
    running relation.py in single-doc mode.
    """
    edges_before = count_csv_rows(HIN_EDGES_CSV)

    # Try importing the incremental function
    try:
        from relation import ingest_single_document
        print(f"\n{'━'*70}")
        print(f"  STEP 1: RELATION EXTRACTION (incremental)")
        print(f"{'━'*70}")
        print(f"  Edges before: {edges_before}")

        new_edges, new_nodes = ingest_single_document(text, doc_id)
        print(f"  New edges extracted: {len(new_edges)}")
        print(f"  New nodes registered: {len(new_nodes)}")

        edges_after = count_csv_rows(HIN_EDGES_CSV)
        print(f"  Edges after: {edges_after} (+{edges_after - edges_before})")
        print(f"  ✓ Step 1 complete")
        return len(new_edges) > 0

    except ImportError:
        print("\n  ⚠  ingest_single_document() not found in relation.py")
        print("  You need to add this function — see the modification guide.")
        print("  Falling back to manual extraction prompt...\n")

        # Fallback: show the user what to do
        print("  Option A: Add ingest_single_document() to relation.py")
        print("  Option B: Run the full batch pipeline:")
        print(f"    python relation.py")
        print(f"  Option C: Continue without new relations (--inference-only)\n")

        resp = input("  Continue anyway with existing graph? [y/N] ").strip().lower()
        if resp != "y":
            sys.exit(1)
        return False


def step2_rebuild_hin():
    """Step 2: Rebuild the HIN from updated hin_edges.csv."""
    run_step(
        "HIN GRAPH CONSTRUCTION",
        [sys.executable, "multilayerhin.py"],
        critical=True,
    )


def step3_compute_features():
    """Step 3: Recompute node features (text + structural + domain)."""
    run_step(
        "NODE FEATURE COMPUTATION",
        [sys.executable, "build_node_features_scm.py",
         "--hin-dir", HIN_DIR,
         "--metapath-dir", METAPATH_DIR,
         "--output-dir", FEATURES_DIR],
        critical=True,
    )


def step4_compute_metapaths():
    """Step 4: Recompute metapath-based structural features."""
    run_step(
        "METAPATH COMPUTATION",
        [sys.executable, "metapath_scm.py"],
        critical=True,
    )


def step5_build_augmented_graph():
    """Step 5: Rebuild augmented heterogeneous graph."""
    run_step(
        "AUGMENTED GRAPH CONSTRUCTION",
        [sys.executable, "build_augmented_features_scm.py",
         "--hin-dir", HIN_DIR,
         "--features-dir", FEATURES_DIR,
         "--metapath-dir", METAPATH_DIR,
         "--output-dir", AUGMENTED_DIR],
        critical=True,
    )


def step6_inference():
    """
    Step 6: Run forward-pass inference with saved model weights.
    No retraining — just loads best_model.pt and runs predict().
    """
    if not Path(CHECKPOINT).exists():
        print(f"\n  ❌ Model checkpoint not found at {CHECKPOINT}")
        print("  You need to train the model first:")
        print(f"    python train_gnn.py --graph {GRAPH_PATH} "
              f"--hin-dir {HIN_DIR} --metapath-dir {METAPATH_DIR}")
        sys.exit(1)

    run_step(
        "GNN INFERENCE (forward pass only)",
        [sys.executable, "train_gnn.py",
         "--graph", GRAPH_PATH,
         "--hin-dir", HIN_DIR,
         "--metapath-dir", METAPATH_DIR,
         "--edges-csv", str(HIN_EDGES_CSV),
         "--eval-only",
         "--checkpoint", CHECKPOINT],
        critical=True,
    )


def step7_analyze(query: str, no_qa: bool = False, output: str = None):
    """Step 7: Run LLM analysis via cascade_llm.py."""
    cmd = [sys.executable, "llm.py", "--query", query]
    if no_qa:
        cmd.append("--no-qa")
    if output:
        cmd.extend(["--output", output])

    # For Q&A mode, we need interactive stdin, so don't capture output
    print(f"\n{'━'*70}")
    print(f"  STEP 7: LLM RISK ANALYSIS")
    print(f"  Query: \"{query}\"")
    print(f"{'━'*70}")

    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"  ⚠  LLM analysis exited with code {result.returncode}")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="CASCADE GNN — Incremental Pipeline Orchestrator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full pipeline from a text string
  python incremental_pipeline.py --text "A cyberattack disrupted TSMC in Taiwan"

  # Full pipeline from a file
  python incremental_pipeline.py --file news_article.txt

  # Skip graph rebuild (just re-infer on existing graph)
  python incremental_pipeline.py --text "earthquake in Japan" --inference-only

  # Full pipeline, save report, no Q&A
  python incremental_pipeline.py --file blog.txt --no-qa --output report.md
        """,
    )

    # Input source
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", type=str,
                        help="Raw text to analyze")
    source.add_argument("--file", type=str,
                        help="Path to text file to analyze")

    # Pipeline control
    parser.add_argument("--inference-only", action="store_true",
                        help="Skip Steps 0-5, go straight to inference + LLM "
                             "using existing graph (fastest)")
    parser.add_argument("--skip-rebuild", action="store_true",
                        help="Skip Steps 2-5 (HIN + features), only do "
                             "relation extraction + inference")
    parser.add_argument("--no-qa", action="store_true",
                        help="Skip interactive Q&A after report")
    parser.add_argument("--backup", action="store_true",
                        help="Backup existing outputs before modifying")
    parser.add_argument("--output", type=str, default=None,
                        help="Save report to file")
    parser.add_argument("--query-override", type=str, default=None,
                        help="Override the auto-extracted scenario query")

    args = parser.parse_args()

    # ── Load input text ──────────────────────────────────────────────────
    if args.text:
        text = args.text
    else:
        fpath = Path(args.file)
        if not fpath.exists():
            print(f"❌ File not found: {fpath}")
            sys.exit(1)
        text = fpath.read_text(encoding="utf-8")

    doc_id = f"inc_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    # ── Extract scenario query for final analysis ────────────────────────
    query = args.query_override or extract_scenario_query(text)

    # ── Pipeline banner ──────────────────────────────────────────────────
    print("\n" + "═"*70)
    print("  CASCADE GNN — INCREMENTAL PIPELINE")
    print("═"*70)
    print(f"  Input:    {len(text)} chars")
    print(f"  Doc ID:   {doc_id}")
    print(f"  Query:    \"{query[:80]}{'...' if len(query) > 80 else ''}\"")
    print(f"  Mode:     {'inference-only' if args.inference_only else 'skip-rebuild' if args.skip_rebuild else 'full pipeline'}")
    print("═"*70)

    t_start = time.time()

    # ── Backup if requested ──────────────────────────────────────────────
    if args.backup:
        backup_outputs(doc_id)

    # ── Run pipeline ─────────────────────────────────────────────────────
    if args.inference_only:
        # Skip everything, just run inference + LLM
        print("\n  ⏩ Skipping Steps 0-5 (--inference-only)")
        step6_inference()
        step7_analyze(query, args.no_qa, args.output)

    elif args.skip_rebuild:
        # Extract relations but don't rebuild graph/features
        step0_ingest_text(text, doc_id)
        has_new = step1_extract_relations(text, doc_id)
        if has_new:
            print("\n  ⚠  New relations extracted but graph not rebuilt.")
            print("  Run without --skip-rebuild to incorporate them.")
        print("\n  ⏩ Skipping Steps 2-5 (--skip-rebuild)")
        step6_inference()
        step7_analyze(query, args.no_qa, args.output)

    else:
        # Full pipeline
        step0_ingest_text(text, doc_id)
        has_new = step1_extract_relations(text, doc_id)

        if has_new:
            step2_rebuild_hin()
            step3_compute_features()
            step4_compute_metapaths()
            step5_build_augmented_graph()
        else:
            print("\n  ℹ  No new relations extracted — skipping graph rebuild")

        step6_inference()
        step7_analyze(query, args.no_qa, args.output)

    # ── Summary ──────────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    print(f"\n{'═'*70}")
    print(f"  PIPELINE COMPLETE — {elapsed:.1f}s total")
    print(f"{'═'*70}")


if __name__ == "__main__":
    main()