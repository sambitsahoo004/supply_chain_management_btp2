import google.generativeai as genai
import json
import time
import random
import os

# ==========================================
# CONFIGURATION
# ==========================================
genai.configure(api_key="YOUR_API_KEY_HERE")

TOTAL_REQUIRED = 1000
BATCH_SIZE = 15  # Slightly smaller batch = better LLM compliance on strict rules
OUTPUT_FILE = "automobile_supply_chain.jsonl"

# ─── Entity pools ─────────────────────────────────────────────────────────────

OEMS = [
    "Toyota Motor Corporation", "Ford Motor Company", "General Motors", "Tesla",
    "Stellantis", "Honda Motor Co.", "Volkswagen AG", "BMW Group",
    "Hyundai Motor Company", "Rivian Automotive", "BYD Auto", "Nissan Motor Co.",
    "Lucid Motors", "Renault Group", "Volvo Cars", "Tata Motors",
    "Geely Automobile", "Subaru Corporation", "Mercedes-Benz Group", "SAIC Motor"
]

# Suppliers pre-tagged with realistic tier levels
SUPPLIERS = [
    # Tier-1 (direct to OEM)
    {"name": "Bosch",                    "tier": "Tier-1"},
    {"name": "Continental AG",           "tier": "Tier-1"},
    {"name": "Magna International",      "tier": "Tier-1"},
    {"name": "Denso Corporation",        "tier": "Tier-1"},
    {"name": "Aptiv",                    "tier": "Tier-1"},
    {"name": "ZF Friedrichshafen",       "tier": "Tier-1"},
    {"name": "Lear Corporation",         "tier": "Tier-1"},
    {"name": "Valeo",                    "tier": "Tier-1"},
    {"name": "Faurecia",                 "tier": "Tier-1"},
    {"name": "BorgWarner",               "tier": "Tier-1"},
    {"name": "Visteon Corporation",      "tier": "Tier-1"},
    {"name": "CATL",                     "tier": "Tier-1"},
    {"name": "LG Energy Solution",       "tier": "Tier-1"},
    {"name": "Samsung SDI",              "tier": "Tier-1"},
    {"name": "Panasonic Automotive",     "tier": "Tier-1"},
    # Tier-2 (supply to Tier-1)
    {"name": "Sensata Technologies",     "tier": "Tier-2"},
    {"name": "Gestamp",                  "tier": "Tier-2"},
    {"name": "Novelis",                  "tier": "Tier-2"},
    {"name": "Nemak",                    "tier": "Tier-2"},
    {"name": "Dana Incorporated",        "tier": "Tier-2"},
    {"name": "Corning Incorporated",     "tier": "Tier-2"},
    {"name": "Modine Manufacturing",     "tier": "Tier-2"},
    {"name": "Tenneco",                  "tier": "Tier-2"},
    {"name": "SK Innovation",            "tier": "Tier-2"},
    {"name": "Umicore",                  "tier": "Tier-2"},
    # Tier-3 (raw material / base processing)
    {"name": "Albemarle Corporation",    "tier": "Tier-3"},
    {"name": "SQM",                      "tier": "Tier-3"},
    {"name": "Livent Corporation",       "tier": "Tier-3"},
    {"name": "Ganfeng Lithium",          "tier": "Tier-3"},
    {"name": "Glencore",                 "tier": "Tier-3"},
    {"name": "Vale S.A.",                "tier": "Tier-3"},
    {"name": "China Molybdenum Co.",     "tier": "Tier-3"},
    {"name": "Piedmont Lithium",         "tier": "Tier-3"},
]

COMPONENTS = [
    "Engine Control Unit (ECU)", "lithium-ion battery pack", "transmission assembly",
    "wiring harness", "automotive-grade semiconductor chip", "lidar sensor",
    "Battery Management System (BMS)", "SiC power module", "airbag control module",
    "anti-lock braking system (ABS)", "onboard charger (OBC)", "radar module",
    "thermal management system", "infotainment system", "DC-DC converter",
    "catalytic converter", "fuel injection system", "electric drive motor",
    "solid-state battery", "head-up display (HUD)", "surround-view camera system",
    "power steering module", "seat belt pretensioner", "differential assembly"
]

RAW_MATERIALS = [
    "lithium", "cobalt", "nickel", "aluminum", "steel", "copper",
    "rare earth metals", "palladium", "graphite", "manganese",
    "neodymium", "dysprosium", "silicon", "magnesium", "platinum",
    "neoprene rubber", "polypropylene", "titanium", "zinc"
]

REGIONS = [
    "Japan", "Germany", "Michigan", "Shanghai", "Thailand", "South Korea",
    "India", "Mexico", "Taiwan", "Poland", "Czech Republic", "Hungary",
    "Brazil", "Chile", "Democratic Republic of Congo", "Indonesia",
    "Vietnam", "Malaysia", "California", "Guangdong Province",
    "Jiangxi Province", "Ontario, Canada", "Texas", "Argentina", "Australia"
]

FACILITIES = [
    "Toyota Kentucky Plant", "Tesla Shanghai Gigafactory",
    "Ford River Rouge Complex", "GM Lordstown Assembly",
    "BMW Spartanburg Plant", "Volkswagen Chattanooga Plant",
    "Honda Marysville Auto Plant", "Mercedes-Benz Tuscaloosa Plant",
    "Hyundai Metaplant Georgia", "CATL Yibin Gigafactory",
    "Panasonic Nevada Gigafactory", "LG Energy Solution Michigan Plant",
    "Samsung SDI Hungary Plant", "Tesla Fremont Factory",
    "Ford Cologne EV Plant", "BYD Shenzhen Assembly Plant",
    "Tata Motors Pune Plant", "Rivian Normal Illinois Plant",
    "Denso Kariya Manufacturing Plant", "Bosch Stuttgart R&D Center"
]

LOGISTICS_NODES = [
    "Port of Los Angeles", "Suez Canal", "Port of Shanghai",
    "Port of Rotterdam", "Port of Busan", "Panama Canal",
    "Strait of Malacca", "Port of Hamburg", "Port of Long Beach",
    "Port of Antwerp", "Trans-Siberian Railway", "Port of Nagoya",
    "Laem Chabang Port", "Port of Tianjin", "Port of Incheon",
    "Detroit-Windsor Tunnel", "Port of Mumbai (JNPT)"
]

RISK_EVENTS = [
    "Strike", "Flood", "Earthquake", "Fire", "Sanction",
    "Trade Tariff", "Bankruptcy", "Pandemic lockdown", "Power outage",
    "Cyberattack", "Port congestion", "Chip shortage", "Drought",
    "Winter storm", "Civil unrest", "Typhoon", "Factory explosion"
]

POLICY_EVENTS = [
    "new export control on semiconductor chips",
    "revised EV subsidy program",
    "updated emission standards for light-duty vehicles",
    "new battery recycling mandate",
    "critical mineral export ban",
    "carbon border adjustment mechanism",
    "domestic content requirements for EV tax credits",
    "import tariff on Chinese-made electric vehicles",
    "rare earth mining restrictions",
    "supply chain due diligence legislation",
    "nickel export quota reduction",
    "EV charging infrastructure mandate",
    "automotive fuel economy standards update",
    "free trade agreement revision",
    "new ESG disclosure requirements for suppliers"
]

FINANCIAL_IMPACTS = [
    "revenue loss of $X million",
    "production cut of X% this quarter",
    "profit warning issued for the fiscal year",
    "price increase of X% passed to customers",
    "write-down of $X million in inventory",
    "operating loss of $X million",
    "capital expenditure reduction of $X million",
    "EBITDA margin contraction of X percentage points",
    "output reduction of X% projected for next quarter"
]

SOURCE_STYLES = [
    "a Reuters-style breaking news article",
    "a Bloomberg industry analysis piece",
    "a Twitter/X thread by a supply chain analyst (use hashtags)",
    "a formal company press release",
    "a Wall Street Journal investigative report",
    "an industry trade blog post with commentary",
    "a Financial Times deep-dive article",
    "an analyst briefing note to investors",
    "a LinkedIn post by an automotive supply chain expert",
    "a short AP news wire bulletin"
]

# ─── Layer definitions ────────────────────────────────────────────────────────

LAYER_1_LABELS    = {"OEM", "Supplier", "Component", "RawMaterial"}
LAYER_2_LABELS    = {"Region", "Facility", "LogisticsNode"}
LAYER_3_LABELS    = {"RiskEvent", "PolicyEvent"}
LAYER_4_LABELS    = {"FinancialImpact", "BankruptcyEvent"}
ALL_VALID_LABELS  = LAYER_1_LABELS | LAYER_2_LABELS | LAYER_3_LABELS | LAYER_4_LABELS

# Physical layer: ALL FOUR must be present (your core requirement)
PHYSICAL_REQUIRED = {"OEM", "Supplier", "Component", "RawMaterial"}

# ==========================================
# RESUME SUPPORT
# ==========================================
def count_existing_records(filepath):
    if not os.path.exists(filepath):
        return 0
    with open(filepath, 'r', encoding='utf-8') as f:
        return sum(1 for line in f if line.strip())

# ==========================================
# VALIDATION — strict layer + physical check
# ==========================================
def validate_record(record):
    """
    PASS conditions:
      1. Has 'text' (str, >30 chars) and 'entities' (list, >=4 items)
      2. Every entity has 'text' and 'label' with a valid label
      3. ALL 4 physical layer labels present: OEM, Supplier, Component, RawMaterial
      4. At least one entity from Layer 2 (Geographic)
      5. At least one entity from Layer 3 (Risk)
      6. At least one entity from Layer 4 (Financial)
      7. Supplier entity must include tier_level attribute
    """
    if not isinstance(record, dict):
        return False, "not a dict"
    if not isinstance(record.get('text'), str) or len(record['text']) < 30:
        return False, "missing or too-short text"
    if not isinstance(record.get('entities'), list) or len(record['entities']) < 4:
        return False, "too few entities (<4)"

    present_labels = set()
    has_supplier_with_tier = False

    for ent in record['entities']:
        if not isinstance(ent, dict):
            return False, "entity not a dict"
        if 'text' not in ent or 'label' not in ent:
            return False, "entity missing text or label key"
        if ent['label'] not in ALL_VALID_LABELS:
            return False, f"unknown label '{ent['label']}'"
        present_labels.add(ent['label'])

        # Check supplier has tier_level
        if ent['label'] == 'Supplier':
            if 'tier_level' in ent and ent['tier_level'] in ('Tier-1', 'Tier-2', 'Tier-3'):
                has_supplier_with_tier = True

    # ── Physical layer: ALL FOUR must be present ──
    missing_physical = PHYSICAL_REQUIRED - present_labels
    if missing_physical:
        return False, f"missing physical entities: {missing_physical}"

    # ── Supplier tier check ──
    if not has_supplier_with_tier:
        return False, "Supplier entity missing tier_level (Tier-1/2/3)"

    # ── Other layers: at least one from each ──
    if not present_labels & LAYER_2_LABELS:
        return False, "missing Layer 2 (Region/Facility/LogisticsNode)"
    if not present_labels & LAYER_3_LABELS:
        return False, "missing Layer 3 (RiskEvent/PolicyEvent)"
    if not present_labels & LAYER_4_LABELS:
        return False, "missing Layer 4 (FinancialImpact/BankruptcyEvent)"

    return True, "ok"

# ==========================================
# PROMPT BUILDER
# ==========================================
def build_prompt():
    # Pick a realistic supply chain scenario:
    # Tier-3 → Tier-2 → Tier-1 → OEM
    t3 = random.choice([s for s in SUPPLIERS if s['tier'] == 'Tier-3'])
    t2 = random.choice([s for s in SUPPLIERS if s['tier'] == 'Tier-2'])
    t1 = random.choice([s for s in SUPPLIERS if s['tier'] == 'Tier-1'])
    oem = random.choice(OEMS)
    comp = random.choice(COMPONENTS)
    mat = random.choice(RAW_MATERIALS)
    region1 = random.choice(REGIONS)
    region2 = random.choice([r for r in REGIONS if r != region1])
    facility = random.choice(FACILITIES)
    logistics = random.choice(LOGISTICS_NODES)
    risk = random.choice(RISK_EVENTS)
    policy = random.choice(POLICY_EVENTS)
    fin = random.choice(FINANCIAL_IMPACTS)
    style = random.choice(SOURCE_STYLES)

    focus = {
        "OEM": oem, "Tier1": t1['name'], "Tier2": t2['name'], "Tier3": t3['name'],
        "Component": comp, "RawMaterial": mat,
        "Region1": region1, "Region2": region2,
        "Facility": facility, "LogisticsNode": logistics,
        "RiskEvent": risk, "PolicyEvent": policy,
        "FinancialImpact": fin, "Style": style
    }

    prompt = f"""
You are an expert synthetic data generator for an automotive supply chain NLP/NER research project.

Generate exactly {BATCH_SIZE} unique, highly realistic supply chain text snippets.

=== THIS BATCH'S DIVERSITY FOCUS ===
Write several records that feature these entities (mix and match across records):
  OEM              : {oem}
  Tier-1 Supplier  : {t1['name']}   → supplies directly to the OEM
  Tier-2 Supplier  : {t2['name']}   → supplies to the Tier-1 supplier
  Tier-3 Supplier  : {t3['name']}   → supplies raw materials to the Tier-2 supplier
  Component        : {comp}
  Raw Material     : {mat}
  Region A         : {region1}
  Region B         : {region2}
  Facility         : {facility}
  Logistics Node   : {logistics}
  Risk Event       : {risk}
  Policy Event     : {policy}
  Financial Impact : {fin}
  Writing Style    : {style}

=== SUPPLY CHAIN HIERARCHY (CRITICAL — follow this in every record) ===
The supply chain flows like this:
  [Tier-3 Supplier] → mines/processes [RawMaterial]
        ↓
  [Tier-2 Supplier] → uses RawMaterial to produce sub-components
        ↓
  [Tier-1 Supplier] → assembles [Component] and delivers to OEM
        ↓
  [OEM]             → assembles final vehicle

Every text must reflect this hierarchy. If only 2 suppliers appear, they must
still be at different tiers and have a logical supply relationship.

=== ENTITY LABEL TAXONOMY ===
Use ONLY these exact labels:

  LAYER 1 — Physical (ALL FOUR MUST appear in every record):
    OEM          → The vehicle manufacturer receiving final components
    Supplier     → A supplier with its tier level (Tier-1, Tier-2, or Tier-3)
    Component    → The automotive part being supplied to the OEM
    RawMaterial  → The upstream raw material (lithium, cobalt, steel, etc.)

  LAYER 2 — Geographic (at least ONE must appear):
    Region       → Country, city, or industrial zone
    Facility     → Named plant, factory, or production site
    LogisticsNode→ Port, canal, shipping lane, rail hub

  LAYER 3 — Risk (at least ONE must appear):
    RiskEvent    → Disruption (Strike, Flood, Sanction, Cyberattack, etc.)
    PolicyEvent  → Government/regulatory action (tariff, export ban, EV mandate, etc.)

  LAYER 4 — Financial (at least ONE must appear):
    FinancialImpact  → Monetary consequence (revenue loss, production cut, etc.)
    BankruptcyEvent  → Insolvency or bankruptcy filing of a supplier or company

=== STRICT OUTPUT RULES ===
1. EVERY record MUST have ALL FOUR Layer-1 labels: OEM, Supplier, Component, RawMaterial.
   Records without ALL FOUR will be REJECTED and wasted.

2. EVERY Supplier entity MUST have a "tier_level" field: "Tier-1", "Tier-2", or "Tier-3".
   If a record has 2 suppliers, give them different tier levels.

3. "text" in each entity must be the EXACT substring as it appears in the "text" field.

4. Each snippet should be 3-5 sentences. Make it read naturally for its source type.

5. Use specific dollar figures, percentages, and dates to increase realism.

6. All {BATCH_SIZE} records must describe DIFFERENT scenarios — no repetition.

7. source_type must be exactly one of: news, tweet, blog, press_release, report

=== EXACT OUTPUT FORMAT ===
Return ONLY a valid JSON array. No markdown, no explanation, no extra text.

[
  {{
    "text": "Full 3-5 sentence realistic snippet.",
    "source_type": "news",
    "entities": [
      {{"text": "Toyota Motor Corporation", "label": "OEM"}},
      {{"text": "Bosch",   "label": "Supplier", "tier_level": "Tier-1"}},
      {{"text": "Sensata Technologies", "label": "Supplier", "tier_level": "Tier-2"}},
      {{"text": "Albemarle Corporation", "label": "Supplier", "tier_level": "Tier-3"}},
      {{"text": "Battery Management System (BMS)", "label": "Component"}},
      {{"text": "lithium", "label": "RawMaterial"}},
      {{"text": "Japan",   "label": "Region"}},
      {{"text": "Strike",  "label": "RiskEvent"}},
      {{"text": "revenue loss of $240 million", "label": "FinancialImpact"}}
    ]
  }}
]
"""
    return prompt, focus

# ==========================================
# BATCH GENERATION
# ==========================================
model = genai.GenerativeModel(
    'gemini-2.5-flash',
    generation_config={"response_mime_type": "application/json"}
)

def generate_batch(batch_num):
    prompt, focus = build_prompt()
    try:
        response = model.generate_content(prompt)
        return json.loads(response.text), focus
    except json.JSONDecodeError as e:
        print(f"  [Batch {batch_num}] JSON parse error: {e}")
        return [], focus
    except Exception as e:
        print(f"  [Batch {batch_num}] API error: {e}")
        return [], focus

# ==========================================
# MAIN PIPELINE
# ==========================================
def run_pipeline():
    already_done = count_existing_records(OUTPUT_FILE)
    total_generated = already_done
    total_rejected = 0

    if already_done > 0:
        print(f"Resuming: {already_done} records already exist.")
    else:
        print(f"Starting generation of {TOTAL_REQUIRED} records...")

    consecutive_errors = 0
    batch_num = 0

    with open(OUTPUT_FILE, 'a', encoding='utf-8') as f:
        while total_generated < TOTAL_REQUIRED:
            batch_num += 1
            print(f"\nBatch {batch_num} | ✅ Written: {total_generated} | ❌ Rejected: {total_rejected} | Target: {TOTAL_REQUIRED}")

            batch_data, focus = generate_batch(batch_num)

            if not batch_data:
                consecutive_errors += 1
                wait = min(60, 5 * consecutive_errors)
                print(f"  Empty batch. Waiting {wait}s...")
                time.sleep(wait)
                continue

            consecutive_errors = 0
            written = rejected = 0

            for record in batch_data:
                valid, reason = validate_record(record)

                if not valid:
                    print(f"  ⚠ REJECTED [{reason}]: {str(record.get('text',''))[:70]}...")
                    rejected += 1
                    total_rejected += 1
                    continue

                record['id'] = f"syn_{total_generated + 1:04d}"
                record['batch_focus'] = {
                    "OEM": focus["OEM"],
                    "RiskEvent": focus["RiskEvent"],
                    "Region": focus["Region1"]
                }
                f.write(json.dumps(record) + '\n')
                f.flush()
                total_generated += 1
                written += 1

                if total_generated >= TOTAL_REQUIRED:
                    break

            print(f"  ✅ Written: {written} | ❌ Rejected: {rejected}")
            time.sleep(4)  # Gemini free tier: ~15 RPM

    print(f"\n{'='*55}")
    print(f"DONE! {total_generated} valid records → {OUTPUT_FILE}")
    print(f"Total rejected: {total_rejected}")

# ==========================================
# SANITY CHECK
# ==========================================
def sanity_check():
    records = [json.loads(l) for l in open(OUTPUT_FILE) if l.strip()]
    print(f"\nTotal records : {len(records)}")

    from collections import Counter

    # Label distribution
    labels = Counter(e['label'] for r in records for e in r['entities'])
    print("\nEntity label distribution:")
    for lbl, cnt in sorted(labels.items(), key=lambda x: -x[1]):
        print(f"  {lbl:22s}: {cnt}")

    # Tier distribution
    tiers = Counter(
        e.get('tier_level') for r in records
        for e in r['entities'] if e['label'] == 'Supplier'
    )
    print("\nSupplier tier distribution:")
    for tier, cnt in sorted(tiers.items()):
        print(f"  {str(tier):10s}: {cnt}")

    # Source type
    sources = Counter(r.get('source_type', 'unknown') for r in records)
    print("\nSource type distribution:")
    for src, cnt in sorted(sources.items(), key=lambda x: -x[1]):
        print(f"  {src:15s}: {cnt}")

    # Layer compliance
    violations = 0
    for r in records:
        lbls = {e['label'] for e in r['entities']}
        if not (PHYSICAL_REQUIRED <= lbls and
                lbls & LAYER_2_LABELS and
                lbls & LAYER_3_LABELS and
                lbls & LAYER_4_LABELS):
            violations += 1
    print(f"\nLayer-violation records: {violations} / {len(records)}")

if __name__ == "__main__":
    run_pipeline()
    print("\nRunning sanity check...")
    sanity_check()
