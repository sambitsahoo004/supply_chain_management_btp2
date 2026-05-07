import json
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from scipy.sparse import csr_matrix, load_npz, save_npz, diags
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: PyTorch not available - weight learning disabled")


# =============================================================================
# CONSTANTS
# =============================================================================

LAYER_MAP = {
    "OEM": "L1", "Supplier": "L1", "Component": "L1", "RawMaterial": "L1",
    "Region": "L2", "Facility": "L2", "LogisticsNode": "L2",
    "RiskEvent": "L3", "PolicyEvent": "L3", "BankruptcyEvent": "L3",
    "FinancialImpact": "L4",
}

CATEGORY_SIMILARITY = "SIMILARITY"
CATEGORY_STRUCTURAL = "STRUCTURAL"
CATEGORY_CAUSAL     = "CAUSAL"


# =============================================================================
# SPARSE UTILITIES
# =============================================================================

def prune_sparse_csr(mat, tol=1e-9, topk=100):
    if mat is None:
        return None
    mat = mat.tocsr().copy()
    mat.data[mat.data < tol] = 0
    mat.eliminate_zeros()
    if topk is None:
        return mat
    rows, cols, data = [], [], []
    for i in range(mat.shape[0]):
        s, e = mat.indptr[i], mat.indptr[i+1]
        if e == s:
            continue
        idx = mat.indices[s:e]
        val = mat.data[s:e]
        if len(val) > topk:
            keep = np.argpartition(val, -topk)[-topk:]
            idx, val = idx[keep], val[keep]
        rows.extend([i]*len(idx))
        cols.extend(idx.tolist())
        data.extend(val.tolist())
    return csr_matrix((np.array(data),(np.array(rows),np.array(cols))), shape=mat.shape)


# =============================================================================
# META-PATH DATACLASS
# KEY UPGRADE: added category and is_causal fields
# =============================================================================

@dataclass
class MetaPath:
    """
    category : SIMILARITY | STRUCTURAL | CAUSAL
    is_causal: True  -> asymmetric A->B->C->D, uses DirectionalSim
               False -> symmetric  A->B->A,   uses standard PathSim
    """
    id:          str
    name:        str
    path:        list
    description: str  = ""
    category:    str  = "SIMILARITY"
    is_causal:   bool = False

    def __repr__(self):
        tag  = "[CAUSAL]" if self.is_causal else f"[{self.category}]"
        hops = " -> ".join(f"{s}-{r}->{d}" for s,r,d in self.path)
        return f"MetaPath({self.id} {tag}: {hops})"

    def is_symmetric(self):
        return bool(self.path) and self.path[0][0] == self.path[-1][2]

    def layer_signature(self):
        layers = [LAYER_MAP.get(self.path[0][0],"?")]
        for _,_,d in self.path:
            layers.append(LAYER_MAP.get(d,"?"))
        return "->".join(layers)

    def start_type(self):
        return self.path[0][0] if self.path else ""

    def end_type(self):
        return self.path[-1][2] if self.path else ""


# =============================================================================
# HAND-CRAFTED META-PATHS  (3 categories)
# =============================================================================

SUPPLY_CHAIN_METAPATHS = [

    # --- CATEGORY 1: SIMILARITY (symmetric A->B->A) --------------------------
    # Answer: "Which suppliers are structurally similar?"
    # Used for: substitution ranking, clustering

    MetaPath("SIM1","Supplier-OEM-Supplier",
        [("Supplier","SUPPLIES","OEM"),("OEM","rev_SUPPLIES","Supplier")],
        "Suppliers sharing the same OEM customer - substitution candidates",
        category=CATEGORY_SIMILARITY),

    MetaPath("SIM2","Supplier-Component-Supplier",
        [("Supplier","PRODUCES","Component"),("Component","rev_PRODUCES","Supplier")],
        "Suppliers producing the same component type - capability overlap",
        category=CATEGORY_SIMILARITY),

    MetaPath("SIM3","Supplier-RawMaterial-Supplier",
        [("Supplier","SOURCES_MATERIAL","RawMaterial"),
         ("RawMaterial","rev_SOURCES_MATERIAL","Supplier")],
        "Suppliers sourcing the same raw material - shared upstream exposure",
        category=CATEGORY_SIMILARITY),

    MetaPath("SIM4","OEM-Supplier-OEM",
        [("OEM","DEPENDS_ON","Supplier"),("Supplier","rev_DEPENDS_ON","OEM")],
        "OEMs sharing the same Tier-1 supplier - common single-source risk",
        category=CATEGORY_SIMILARITY),

    MetaPath("SIM5","RiskEvent-Supplier-RiskEvent",
        [("RiskEvent","AFFECTS","Supplier"),("Supplier","rev_AFFECTS","RiskEvent")],
        "Risk events co-affecting the same supplier - correlated shock cluster",
        category=CATEGORY_SIMILARITY),

    MetaPath("SIM6","FinancialImpact-RiskEvent-FinancialImpact",
        [("FinancialImpact","ATTRIBUTED_TO","RiskEvent"),
         ("RiskEvent","rev_ATTRIBUTED_TO","FinancialImpact")],
        "Financial impacts sharing the same root-cause risk event",
        category=CATEGORY_SIMILARITY),

    # --- CATEGORY 2: STRUCTURAL (geography-mediated symmetric) ---------------
    # Answer: "Which entities share regional or infrastructure exposure?"
    # Used for: regional risk grouping, facility co-location detection

    MetaPath("STR1","Supplier-Region-Supplier",
        [("Supplier","OPERATES_IN","Region"),("Region","rev_OPERATES_IN","Supplier")],
        "Suppliers co-located in the same region - shared geo risk",
        category=CATEGORY_STRUCTURAL),

    MetaPath("STR2","Supplier-Facility-Supplier",
        [("Supplier","OWNS","Facility"),("Facility","OWNED_BY","Supplier")],
        "Suppliers with overlapping facility footprint",
        category=CATEGORY_STRUCTURAL),

    MetaPath("STR3","Facility-Region-Facility",
        [("Facility","LOCATED_IN","Region"),("Region","rev_LOCATED_IN","Facility")],
        "Facilities co-located in the same region - disaster co-exposure",
        category=CATEGORY_STRUCTURAL),

    MetaPath("STR4","RawMaterial-Region-RawMaterial",
        [("RawMaterial","EXTRACTED_IN","Region"),
         ("Region","rev_EXTRACTED_IN","RawMaterial")],
        "Raw materials from the same extraction region - concentration risk",
        category=CATEGORY_STRUCTURAL),

    MetaPath("STR5","RiskEvent-Region-RiskEvent",
        [("RiskEvent","OCCURS_IN","Region"),("Region","rev_OCCURS_IN","RiskEvent")],
        "Risk events in the same region - geographic shock clustering",
        category=CATEGORY_STRUCTURAL),

    # --- CATEGORY 3: CAUSAL (directed A->B->C->D) ----------------------------
    # Answer: "How does a shock propagate to financial outcome?"
    # is_causal=True -> uses DirectionalSim (not PathSim)
    # THIS is the upgrade - most CTI pipelines miss these entirely

    MetaPath("CAU1","RiskEvent->Supplier->OEM->FinancialImpact",
        [("RiskEvent","AFFECTS","Supplier"),
         ("Supplier","SUPPLIES","OEM"),
         ("OEM","INCURS","FinancialImpact")],
        "CORE CAUSAL CHAIN: disruption hits supplier -> propagates to OEM -> financial loss",
        category=CATEGORY_CAUSAL, is_causal=True),

    MetaPath("CAU2","PolicyEvent->Supplier->OEM->FinancialImpact",
        [("PolicyEvent","RESTRICTS","Supplier"),
         ("Supplier","SUPPLIES","OEM"),
         ("OEM","INCURS","FinancialImpact")],
        "Policy cascade: trade restriction -> supplier constrained -> OEM financial hit",
        category=CATEGORY_CAUSAL, is_causal=True),

    MetaPath("CAU3","RiskEvent->Component->Supplier->OEM",
        [("RiskEvent","HALTS_SUPPLY_OF","Component"),
         ("Component","rev_PRODUCES","Supplier"),
         ("Supplier","SUPPLIES","OEM")],
        "Component scarcity: risk halts component -> supplier cant produce -> OEM starved",
        category=CATEGORY_CAUSAL, is_causal=True),

    MetaPath("CAU4","RiskEvent->Facility->Supplier->FinancialImpact",
        [("RiskEvent","DAMAGES","Facility"),
         ("Facility","OWNED_BY","Supplier"),
         ("Supplier","REPORTS","FinancialImpact")],
        "Physical damage chain: risk damages facility -> supplier reports financial impact",
        category=CATEGORY_CAUSAL, is_causal=True),

    MetaPath("CAU5","Region->RiskEvent->Supplier->OEM",
        [("Region","rev_OCCURS_IN","RiskEvent"),
         ("RiskEvent","AFFECTS","Supplier"),
         ("Supplier","SUPPLIES","OEM")],
        "Geographic shock: region-level event -> local supplier hit -> OEM disrupted",
        category=CATEGORY_CAUSAL, is_causal=True),

    MetaPath("CAU6","BankruptcyEvent->Supplier->OEM->FinancialImpact",
        [("BankruptcyEvent","COLLAPSES","Supplier"),
         ("Supplier","SUPPLIES","OEM"),
         ("OEM","INCURS","FinancialImpact")],
        "Bankruptcy cascade: supplier collapses -> OEM loses source -> financial loss",
        category=CATEGORY_CAUSAL, is_causal=True),

    MetaPath("CAU7","PolicyEvent->RawMaterial->Supplier->OEM",
        [("PolicyEvent","IMPACTS","RawMaterial"),
         ("RawMaterial","rev_SOURCES_MATERIAL","Supplier"),
         ("Supplier","SUPPLIES","OEM")],
        "Trade policy: tariff on material -> sourcing supplier constrained -> OEM gap",
        category=CATEGORY_CAUSAL, is_causal=True),

    MetaPath("CAU8","RiskEvent->LogisticsNode->Supplier->OEM",
        [("RiskEvent","DISRUPTS","LogisticsNode"),
         ("LogisticsNode","rev_SHIPS_VIA","Supplier"),
         ("Supplier","SUPPLIES","OEM")],
        "Logistics disruption: risk blocks route -> supplier cant ship -> OEM starved",
        category=CATEGORY_CAUSAL, is_causal=True),
]

class MatrixLoader:

    def __init__(self, hin_dir):
        self.hin_dir       = Path(hin_dir)
        self.relations_dir = self.hin_dir / "relations"
        self.nodes_dir     = self.hin_dir / "nodes"
        self.catalogue     = self._load_catalogue()
        self.type_to_gids  = self._load_gids()
        self._raw_cache     = {}
        self._weighted_cache = {}

    def _load_catalogue(self):
        f = self.relations_dir / "relation_catalogue.json"
        if not f.exists():
            raise FileNotFoundError(f"relation_catalogue.json not found: {f}")
        with open(f,"r",encoding="utf-8") as fh:
            return json.load(fh)

    def _load_gids(self):
        f = self.nodes_dir / "type_to_gids.json"
        if not f.exists():
            return {}
        with open(f,"r",encoding="utf-8") as fh:
            return json.load(fh)

    def get_matrix(self, src_type, relation, dst_type, weighted=True):
        """
        weighted=True (default): row-normalised confidence scores.
        High-confidence Supplier->OEM edge (0.95) > low-conf edge (0.51).
        This makes PathSim scores reflect actual dependency strength, not
        just co-occurrence counts.
        weighted=False: binary 0/1 (original CTI behaviour).
        """
        key   = (src_type, relation, dst_type)
        cache = self._weighted_cache if weighted else self._raw_cache
        if key in cache:
            return cache[key]
        cat_key = f"{src_type}__{relation}__{dst_type}"
        entry   = self.catalogue.get(cat_key)
        if entry is None:
            return None
        adj_file = self.relations_dir / entry.get("adj_file","")
        if not adj_file.exists():
            return None
        try:
            mat = load_npz(str(adj_file))
        except Exception as e:
            print(f"  Error loading {adj_file.name}: {e}")
            return None
        if not weighted:
            b = mat.copy(); b.data[:] = 1.0
            cache[key] = b.tocsr(); return cache[key]
        # Row-normalise so each source node's outgoing weights sum to 1
        mat      = mat.tocsr().astype(np.float32)
        row_sum  = np.array(mat.sum(axis=1)).flatten()
        row_sum[row_sum == 0] = 1.0
        D_inv    = diags(1.0/row_sum)
        cache[key] = (D_inv @ mat).tocsr()
        return cache[key]

    def get_available_relations(self):
        return [(v["src_type"],v["relation"],v["dst_type"])
                for v in self.catalogue.values()]

    def get_node_count(self, node_type):
        return len(self.type_to_gids.get(node_type,[]))


# =============================================================================
# AUTO ENUMERATOR (symmetric only — causal paths are hand-crafted)
# =============================================================================

def enumerate_symmetric_metapaths(loader, start_type, max_mid=2):
    rels = loader.get_available_relations()
    out_e = defaultdict(list); in_e = defaultdict(list)
    for s,r,d in rels:
        out_e[s].append((r,d)); in_e[d].append((r,s))

    def valid(path):
        for s,r,d in path:
            m = loader.get_matrix(s,r,d,weighted=True)
            if m is None or getattr(m,"nnz",0)==0: return False
        return True

    mps, cnt = [], 0

    if max_mid>=1:
        mids = {d for _,d in out_e.get(start_type,[])} | {s for _,s in in_e.get(start_type,[])}
        for mid in sorted(mids):
            fwd = [(r,d) for r,d in out_e.get(start_type,[]) if d==mid]
            bwd = [(r,s) for r,s in in_e.get(start_type,[]) if s==mid]
            for r1,_ in fwd:
                for r2,_ in bwd:
                    path = [(start_type,r1,mid),(mid,r2,start_type)]
                    if not valid(path): continue
                    mid_l   = LAYER_MAP.get(mid,"?")
                    start_l = LAYER_MAP.get(start_type,"?")
                    cat = CATEGORY_STRUCTURAL if mid_l!=start_l else CATEGORY_SIMILARITY
                    mp_id = f"auto_{start_type}_{r1}_{mid}_{r2}_{cnt}"
                    mps.append(MetaPath(mp_id,f"{start_type}-{r1}>{mid}-{r2}>{start_type}",
                                        path,"auto A-B-A",category=cat))
                    cnt += 1

    if max_mid>=2:
        mids = {d for _,d in out_e.get(start_type,[])} | {s for _,s in in_e.get(start_type,[])}
        for mid in sorted(mids):
            mid2s = ({d for _,d in out_e.get(mid,[]) if d!=start_type} |
                     {s for _,s in in_e.get(mid,[])  if s!=start_type})
            for mid2 in sorted(mid2s):
                fab = [(r,d) for r,d in out_e.get(start_type,[]) if d==mid]
                fbc = [(r,d) for r,d in out_e.get(mid,[]) if d==mid2]
                bcb = [(r,s) for r,s in in_e.get(mid,[]) if s==mid2]
                bba = [(r,s) for r,s in in_e.get(start_type,[]) if s==mid]
                for r1,_ in fab:
                    for r2,_ in fbc:
                        for r3,_ in bcb:
                            for r4,_ in bba:
                                path = [(start_type,r1,mid),(mid,r2,mid2),
                                        (mid2,r3,mid),(mid,r4,start_type)]
                                if not valid(path): continue
                                cat = (CATEGORY_STRUCTURAL
                                       if any(LAYER_MAP.get(t)!=LAYER_MAP.get(start_type)
                                              for t in [mid,mid2])
                                       else CATEGORY_SIMILARITY)
                                mp_id = (f"auto_{start_type}_{r1}_{mid}_{r2}_"
                                         f"{mid2}_{r3}_{mid}_{r4}_{cnt}")
                                mps.append(MetaPath(mp_id,
                                    f"{start_type}-{r1}>{mid}-{r2}>{mid2}-{r3}>{mid}-{r4}>{start_type}",
                                    path,"auto A-B-C-B-A",category=cat))
                                cnt += 1
    return mps


# =============================================================================
# META-PATH COMPUTER
# =============================================================================

class MetaPathComputer:

    def __init__(self, loader):
        self.loader = loader
        self._cache = {}

    def compute_commuting_matrix(self, mp, verbose=True):
        if mp.id in self._cache: return self._cache[mp.id]
        tag = "[CAUSAL]" if mp.is_causal else f"[{mp.category}]"
        if verbose: print(f"\n  {mp.id} {tag}  {mp.layer_signature()}")
        matrices = []
        for s,r,d in mp.path:
            mat = self.loader.get_matrix(s,r,d,weighted=True)
            if mat is None:
                print(f"    MISSING: {s}-{r}->{d}"); return None
            matrices.append(mat)
            if verbose: print(f"    loaded {s}-{r}->{d}  {mat.shape}")
        result = matrices[0].tocsr()
        for i,mat in enumerate(matrices[1:],1):
            result = result @ mat
            result = prune_sparse_csr(result,tol=1e-9,topk=100)
            if verbose: print(f"    step {i}: {result.shape}  nnz={result.nnz}")
        self._cache[mp.id] = result
        return result

    def compute_all(self, metapaths):
        print("\n" + "="*65)
        print("COMPUTING COMMUTING MATRICES")
        print("="*65)
        results = {}
        for mp in metapaths:
            C = self.compute_commuting_matrix(mp, verbose=True)
            if C is not None: results[mp.id] = C
        print(f"\n  {len(results)}/{len(metapaths)} matrices computed")
        return results


# =============================================================================
# SIMILARITY COMPUTERS
#
# PathSimComputer     -- symmetric paths (SIMILARITY + STRUCTURAL)
# DirectionalSim      -- NEW: causal paths (CAUSAL)
#
# Why two measures?
#   PathSim requires square symmetric C (diagonal C[i,i] is meaningful).
#   Causal commuting matrices are rectangular (RiskEvent x FinancialImpact)
#   so diagonal is undefined.
#   DirectionalSim: S[i,j] = M[i,j] / (row_sum[i] + col_sum[j] + eps)
#   Measures "how strongly does source i causally reach target j?"
# =============================================================================

class PathSimComputer:

    @staticmethod
    def compute_pathsim(C, epsilon=1e-10):
        print(f"    PathSim {C.shape}")
        diag  = np.array(C.diagonal()).flatten()
        C_coo = C.tocoo()
        if C_coo.data.size == 0:
            return csr_matrix(C.shape)
        ps = []
        for i,j,c in zip(C_coo.row, C_coo.col, C_coo.data):
            denom = diag[i]+diag[j]
            ps.append(2.0*c/denom if denom>epsilon else 0.0)
        S = csr_matrix((ps,(C_coo.row,C_coo.col)), shape=C.shape)
        if S.data.size > 0:
            print(f"    nnz={S.nnz}  min={S.data.min():.4f}  "
                  f"max={S.data.max():.4f}  mean={S.data.mean():.4f}")
        return S

    @staticmethod
    def compute_all(commuting, mp_index):
        print("\n" + "="*65)
        print("COMPUTING PATHSIM (symmetric paths)")
        print("="*65)
        sims = {}
        for mp_id, C in commuting.items():
            mp = mp_index.get(mp_id)
            if mp is None or mp.is_causal: continue
            print(f"\n  {mp_id}")
            S = PathSimComputer.compute_pathsim(C)
            if S.nnz > 0: sims[mp_id] = S
            else: print(f"    empty PathSim - skipped")
        print(f"\n  {len(sims)} PathSim matrices computed")
        return sims


class DirectionalSimComputer:
    """
    Asymmetric similarity for causal meta-paths.
    S[i,j] = M[i,j] / (row_sum[i] + col_sum[j] + eps)
    High value = i is a major causal driver reaching j through this path.
    """

    @staticmethod
    def compute_directional_sim(M, epsilon=1e-10):
        print(f"    DirectionalSim {M.shape}")
        M_csr    = M.tocsr().astype(np.float32)
        row_sums = np.array(M_csr.sum(axis=1)).flatten()
        col_sums = np.array(M_csr.sum(axis=0)).flatten()
        M_coo    = M_csr.tocoo()
        if M_coo.data.size == 0:
            return csr_matrix(M.shape)
        ds = []
        for i,j,v in zip(M_coo.row, M_coo.col, M_coo.data):
            denom = row_sums[i]+col_sums[j]+epsilon
            ds.append(float(v)/denom)
        S = csr_matrix((ds,(M_coo.row,M_coo.col)), shape=M.shape)
        if S.data.size > 0:
            print(f"    nnz={S.nnz}  min={S.data.min():.4f}  "
                  f"max={S.data.max():.4f}  mean={S.data.mean():.4f}")
        return S

    @staticmethod
    def compute_all(commuting, mp_index):
        print("\n" + "="*65)
        print("COMPUTING DIRECTIONAL SIM (causal paths)")
        print("="*65)
        sims = {}
        for mp_id, M in commuting.items():
            mp = mp_index.get(mp_id)
            if mp is None or not mp.is_causal: continue
            print(f"\n  {mp_id}  [{mp.start_type()} -> {mp.end_type()}]")
            S = DirectionalSimComputer.compute_directional_sim(M)
            if S.nnz > 0: sims[mp_id] = S
            else: print(f"    empty DirectionalSim - skipped")
        print(f"\n  {len(sims)} DirectionalSim matrices computed")
        return sims


# =============================================================================
# TRAINING DATA PREPARATOR
# =============================================================================

class TrainingDataPreparator:

    def __init__(self, loader, seed=42):
        self.loader = loader
        self.rng    = np.random.RandomState(seed)

    def create_proxy_labels(self, node_type, num_positives=500, num_negatives=1000):
        print(f"\n  Proxy labels for: {node_type}")
        all_edges = []
        max_local_idx = 0   # track actual matrix dimension

        for s,r,d in self.loader.get_available_relations():
            if s==node_type and d==node_type:
                mat = self.loader.get_matrix(s,r,d,weighted=False)
                if mat is not None:
                    coo = mat.tocoo()
                    # coo.row / coo.col are LOCAL positions (0..mat.shape[0]-1)
                    # mat.shape[0] is the true local node count for this relation
                    max_local_idx = max(max_local_idx, mat.shape[0])
                    all_edges.extend(zip(coo.row.tolist(), coo.col.tolist()))

        if not all_edges:
            print(f"  No same-type edges for {node_type}")
            return np.array([]), np.array([])

        all_edges     = list(set(all_edges))
        num_positives = min(num_positives, len(all_edges))
        idx           = self.rng.choice(len(all_edges), size=num_positives, replace=False)
        positives     = np.array([all_edges[i] for i in idx])

        # Use the actual local matrix size for negative sampling —
        # NOT the global gid count, which can be much larger.
        # This guarantees all (i,j) pairs are valid indices into PathSim matrices.
        n_local   = max_local_idx if max_local_idx > 0 else self.loader.get_node_count(node_type)
        edge_set  = set(all_edges)
        negatives, att = [], 0
        while len(negatives)<num_negatives and att<num_negatives*10:
            i,j = self.rng.randint(0,n_local), self.rng.randint(0,n_local)
            if i!=j and (i,j) not in edge_set:
                negatives.append((i,j)); edge_set.add((i,j))
            att += 1
        print(f"  {len(positives)} pos / {len(negatives)} neg  (matrix dim={n_local})")
        return positives, np.array(negatives)


# =============================================================================
# BPR WEIGHT LEARNER
# =============================================================================

class MetaPathWeightLearner:

    def __init__(self, num_metapaths):
        self.num_metapaths  = num_metapaths
        self.weights_logits = None
        if TORCH_AVAILABLE:
            self.weights_logits = nn.Parameter(torch.zeros(num_metapaths))

    def get_weights(self):
        if not TORCH_AVAILABLE or self.weights_logits is None:
            return np.ones(self.num_metapaths)/max(self.num_metapaths,1)
        with torch.no_grad():
            return torch.softmax(self.weights_logits,dim=0).cpu().numpy()

    def compute_combined(self, sims, weights=None):
        if weights is None: weights = self.get_weights()
        if not sims:
            return None
        shape = sims[0].shape
        combined = csr_matrix(shape, dtype=np.float32)
        skipped = 0
        for w,S in zip(weights,sims):
            if S.shape==shape:
                combined = combined + w*S
            else:
                skipped += 1
        if skipped > 0:
            print(f"    ⚠ compute_combined: skipped {skipped}/{len(sims)} matrices "
                  f"with shape != {shape}")
        return combined

    def train(self, similarities, positives, negatives,
              epochs=100, lr=0.01, verbose=True):
        if not TORCH_AVAILABLE or len(positives)==0:
            unif = np.ones(self.num_metapaths)/max(self.num_metapaths,1)
            return {"weights":unif.tolist(),"loss_history":[]}
        print(f"\n  BPR weight learning ({epochs} epochs, lr={lr})")
        mp_ids = sorted(similarities.keys())
        S_list = [similarities[k].tocsr() for k in mp_ids]
        device = torch.device("cpu")
        self.weights_logits = nn.Parameter(torch.zeros(self.num_metapaths).to(device))
        opt  = torch.optim.Adam([self.weights_logits], lr=lr)
        bs   = min(100,len(positives))
        hist = []
        # Clamp all pair indices to the minimum matrix dimension across paths.
        # PathSim matrices are (n_type x n_type) but n_type can differ per relation.
        # Using the minimum guarantees no out-of-range indexing.
        min_dim = min(S.shape[0] for S in S_list)
        if min_dim == 0:
            unif = np.ones(self.num_metapaths)/max(self.num_metapaths,1)
            return {"weights":unif.tolist(),"loss_history":[]}
        # Keep only pairs whose both indices are < min_dim
        pos_mask = (positives[:,0] < min_dim) & (positives[:,1] < min_dim)
        neg_mask = (negatives[:,0] < min_dim) & (negatives[:,1] < min_dim)
        positives = positives[pos_mask]
        negatives = negatives[neg_mask]
        if len(positives) == 0:
            print(f"  No valid pairs after clamping to matrix dim={min_dim}. Using uniform weights.")
            unif = np.ones(self.num_metapaths)/max(self.num_metapaths,1)
            return {"weights":unif.tolist(),"loss_history":[]}
        bs = min(100, len(positives))
        print(f"  Matrix dim={min_dim}, valid pos={len(positives)}, valid neg={len(negatives)}")

        for ep in range(epochs):
            opt.zero_grad()
            w  = torch.softmax(self.weights_logits,dim=0)
            pi = np.random.choice(len(positives),bs,replace=False)
            ni = np.random.choice(max(len(negatives),1),bs,replace=(len(negatives)<bs))
            pp,np_ = positives[pi], negatives[ni] if len(negatives)>0 else positives[pi]
            Sp = [np.array([S[i,j] for i,j in pp],np.float32) for S in S_list]
            Sn = [np.array([S[i,j] for i,j in np_],np.float32) for S in S_list]
            Sp_t = torch.from_numpy(np.stack(Sp)).to(device)
            Sn_t = torch.from_numpy(np.stack(Sn)).to(device)
            s_pos = (w.unsqueeze(1)*Sp_t).sum(0)
            s_neg = (w.unsqueeze(1)*Sn_t).sum(0)
            loss  = -torch.log(torch.sigmoid(s_pos-s_neg+1e-10)+1e-12).mean()
            loss.backward(); opt.step()
            hist.append(float(loss.item()))
            if verbose and (ep+1)%10==0:
                print(f"    epoch {ep+1:>3}: loss={loss.item():.4f}  "
                      f"w={w.detach().cpu().numpy().round(3)}")
        final = torch.softmax(self.weights_logits,dim=0).detach().cpu().numpy()
        return {"weights":final.tolist(),"metapath_ids":mp_ids,
                "loss_history":hist,"num_epochs":epochs}


# =============================================================================
# PIPELINE
# =============================================================================

class MetaPathPipeline:

    def __init__(self, hin_dir, output_dir):
        self.hin_dir    = Path(hin_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.loader     = MatrixLoader(hin_dir)
        self.computer   = MetaPathComputer(self.loader)
        self.preparator = TrainingDataPreparator(self.loader)
        self.metapaths           = []
        self.commuting_matrices  = {}
        self.sym_similarities    = {}
        self.causal_similarities = {}
        self.sym_weights         = {}
        self.causal_weights      = {}
        self.combined_sym        = None

    def run(self, target_node_type="Supplier", num_positives=500,
            num_negatives=1000, train_epochs=100, learning_rate=0.01,
            causal_only=False, skip_causal=False):

        print("\n" + "="*65)
        print("  META-PATH PIPELINE v2  -  Automobile Supply Chain")
        print("="*65)

        # Step A: Collect paths
        self._collect_metapaths(target_node_type, causal_only, skip_causal)
        if not self.metapaths:
            print("No meta-paths available. Exiting."); return
        self._print_summary()

        # Step B: Commuting matrices
        mp_index = {mp.id:mp for mp in self.metapaths}
        self.commuting_matrices = self.computer.compute_all(self.metapaths)
        self._save_commuting_matrices()

        # Step C: Similarities (split by category)
        self.sym_similarities    = PathSimComputer.compute_all(
            self.commuting_matrices, mp_index)
        self.causal_similarities = DirectionalSimComputer.compute_all(
            self.commuting_matrices, mp_index)
        self._save_similarities()

        # Step D: Training labels
        anchor = target_node_type if target_node_type.lower()!="all" else "Supplier"
        positives, negatives = self.preparator.create_proxy_labels(
            anchor, num_positives, num_negatives)
        if len(positives)==0:
            positives, negatives = self._derive_labels(anchor,
                                                       num_positives, num_negatives)

        # Step E: Weight learning
        if self.sym_similarities:
            learner = MetaPathWeightLearner(len(self.sym_similarities))
            self.sym_weights = learner.train(self.sym_similarities, positives,
                                             negatives, train_epochs, learning_rate)
            if len(positives)>0:
                w   = np.array(self.sym_weights["weights"])
                ids = self.sym_weights.get("metapath_ids",
                                           list(self.sym_similarities.keys()))
                self.combined_sym = learner.compute_combined(
                    [self.sym_similarities[k] for k in ids], w)
                self.combined_sym = prune_sparse_csr(self.combined_sym,
                                                     tol=1e-9, topk=200)
            else:
                sims = list(self.sym_similarities.values())
                self.combined_sym = sum(sims)/len(sims)

        if self.causal_similarities:
            n = len(self.causal_similarities)
            self.causal_weights = {
                "weights": [1.0/n]*n,
                "metapath_ids": list(self.causal_similarities.keys()),
                "note": "uniform - causal paths have no same-type training signal"
            }
            print(f"\n  {n} causal similarity matrices kept per-path "
                  f"(rectangular - different shapes)")

        self._save_results()
        print("\n" + "="*65)
        print("  PIPELINE COMPLETE")
        print("="*65)
        print(f"\n  Outputs: {self.output_dir.absolute()}")

    def _collect_metapaths(self, target_node_type, causal_only, skip_causal):
        """
        Collect meta-paths RELEVANT to target_node_type.

        KEY FIX (v2.1):
        Symmetric paths (SIMILARITY / STRUCTURAL) are only included if their
        start AND end type equal target_node_type.  This guarantees the
        commuting matrix C is square with shape (n_target, n_target), and
        PathSim / combined_similarity_sym.npz will have the correct dimension.

        Causal paths are included if target_node_type is the SOURCE (start)
        of the causal chain — the commuting matrix is rectangular, which is
        fine for DirectionalSim.

        When target_node_type == "all", all paths are collected (legacy).
        """
        run_all = target_node_type.lower() == "all"
        validated = []

        for mp in SUPPLY_CHAIN_METAPATHS:
            if causal_only and not mp.is_causal: continue
            if skip_causal and mp.is_causal: continue

            # ── Relevance filter (NEW) ────────────────────────────────────
            if not run_all:
                if mp.is_causal:
                    # Causal: only include if target is the source of the chain
                    if mp.start_type() != target_node_type:
                        continue
                else:
                    # Symmetric: must start AND end at target_node_type
                    if mp.start_type() != target_node_type or \
                       mp.end_type()   != target_node_type:
                        continue

            ok = all(
                self.loader.get_matrix(s,r,d,weighted=True) is not None and
                getattr(self.loader.get_matrix(s,r,d,weighted=True),"nnz",0)>0
                for s,r,d in mp.path)
            if ok: validated.append(mp)
            else: print(f"  Skipping {mp.id} - missing matrix")
        print(f"\n  Hand-crafted: {len(validated)}/{len(SUPPLY_CHAIN_METAPATHS)} validated")

        if not causal_only:
            all_rels = self.loader.get_available_relations()
            starts   = (sorted({s for s,_,_ in all_rels}|{d for _,_,d in all_rels})
                        if run_all else [target_node_type])
            existing = {mp.name for mp in validated}
            for start in starts:
                auto = enumerate_symmetric_metapaths(self.loader, start, max_mid=2)
                new  = [mp for mp in auto if mp.name not in existing]
                if new:
                    print(f"  Auto-enumerated {len(new)} new symmetric paths for '{start}'")
                    validated.extend(new)
                    existing.update(mp.name for mp in new)
        self.metapaths = validated

    def _print_summary(self):
        cats = {CATEGORY_SIMILARITY:[], CATEGORY_STRUCTURAL:[], CATEGORY_CAUSAL:[]}
        for mp in self.metapaths: cats[mp.category].append(mp)
        print(f"\n  Meta-path inventory ({len(self.metapaths)} total):")
        for cat, mps in cats.items():
            print(f"\n  [{cat}]  {len(mps)} paths")
            for mp in mps:
                print(f"    {mp.id:12s}  {mp.layer_signature():20s}  {mp.description[:55]}")

    def _derive_labels(self, anchor, n_pos, n_neg):
        pairs = set()
        # Only use symmetric commuting matrices for label derivation
        # (these have shape n_anchor x n_anchor after the filtering fix)
        n_nodes = 0
        for mp_id, C in self.commuting_matrices.items():
            mp = next((m for m in self.metapaths if m.id==mp_id), None)
            if mp is None or mp.is_causal: continue
            # Use the matrix dimension as the authoritative node count
            n_nodes = max(n_nodes, C.shape[0])
            coo = C.tocoo()
            for i,j,v in zip(coo.row,coo.col,coo.data):
                if i!=j and v>0: pairs.add((int(i),int(j)))
                if len(pairs)>=n_pos: break
            if len(pairs)>=n_pos: break
        if not pairs: return np.array([]), np.array([])
        positives = np.array(list(pairs))
        if n_nodes==0:
            n_nodes = self.loader.get_node_count(anchor)
        if n_nodes==0: return positives, np.array([])
        pos_set = set(map(tuple,positives))
        rng = np.random.RandomState(42)
        negs, att = [], 0
        while len(negs)<n_neg and att<n_neg*20:
            i,j = rng.randint(0,n_nodes), rng.randint(0,n_nodes)
            if i!=j and (i,j) not in pos_set: negs.append((i,j))
            att += 1
        return positives, np.array(negs)

    def _save_commuting_matrices(self):
        d = self.output_dir/"commuting_matrices"; d.mkdir(exist_ok=True)
        for mp_id,C in self.commuting_matrices.items():
            save_npz(str(d/f"{mp_id}_commuting.npz"), C)
        print(f"\n  Saved {len(self.commuting_matrices)} commuting matrices")

    def _save_similarities(self):
        sym_d    = self.output_dir/"similarities_pathsim"; sym_d.mkdir(exist_ok=True)
        causal_d = self.output_dir/"similarities_directional"; causal_d.mkdir(exist_ok=True)
        for mp_id,S in self.sym_similarities.items():
            save_npz(str(sym_d/f"{mp_id}_pathsim.npz"), S)
        for mp_id,S in self.causal_similarities.items():
            save_npz(str(causal_d/f"{mp_id}_directional.npz"), S)
        print(f"  Saved {len(self.sym_similarities)} PathSim + "
              f"{len(self.causal_similarities)} DirectionalSim matrices")

    def _save_results(self):
        if self.combined_sym is not None:
            save_npz(str(self.output_dir/"combined_similarity_sym.npz"), self.combined_sym)
            print(f"  💾 combined_similarity_sym.npz  shape={self.combined_sym.shape}  "
                  f"nnz={self.combined_sym.nnz}")
        all_weights = {"similarity_paths":self.sym_weights,"causal_paths":self.causal_weights}
        with open(self.output_dir/"metapath_weights.json","w") as fh:
            json.dump(all_weights, fh, indent=2)
        mp_index = {mp.id:mp for mp in self.metapaths}
        report = {
            "summary": {
                "total":      len(self.metapaths),
                "similarity": sum(1 for m in self.metapaths if m.category==CATEGORY_SIMILARITY),
                "structural": sum(1 for m in self.metapaths if m.category==CATEGORY_STRUCTURAL),
                "causal":     sum(1 for m in self.metapaths if m.category==CATEGORY_CAUSAL),
            },
            "metapaths": [{
                "id":mp.id,"name":mp.name,"category":mp.category,
                "is_causal":mp.is_causal,"layer_signature":mp.layer_signature(),
                "description":mp.description,
                "path":[f"{s}-{r}->{d}" for s,r,d in mp.path],
                "commuting_nnz":int(self.commuting_matrices[mp.id].nnz)
                    if mp.id in self.commuting_matrices else 0,
                "similarity_nnz":(
                    int(self.sym_similarities[mp.id].nnz) if mp.id in self.sym_similarities
                    else int(self.causal_similarities[mp.id].nnz) if mp.id in self.causal_similarities
                    else 0),
            } for mp in self.metapaths],
            "sym_weights":self.sym_weights,"causal_weights":self.causal_weights,
        }
        with open(self.output_dir/"metapath_report.json","w") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
        cats = report["summary"]
        print(f"\n  Saved metapath_weights.json + metapath_report.json")
        print(f"  {cats['similarity']} similarity  {cats['structural']} structural  "
              f"{cats['causal']} causal paths")

# Entity types where causal paths are meaningful as source/anchor
CAUSAL_SOURCE_TYPES = {"RiskEvent", "PolicyEvent", "BankruptcyEvent", "Region"}

# Entity types where only similarity paths make sense (they are destinations
# in causal chains, not sources)
SIMILARITY_ONLY_TYPES = {"FinancialImpact", "Component", "RawMaterial",
                          "Facility", "LogisticsNode"}

# All 11 entity types in the schema
ALL_ENTITY_TYPES = [
    # L1 Physical — highest priority
    "Supplier", "OEM", "Component", "RawMaterial",
    # L2 Geographic
    "Region", "Facility", "LogisticsNode",
    # L3 Risk
    "RiskEvent", "PolicyEvent", "BankruptcyEvent",
    # L4 Financial
    "FinancialImpact",
]


def run_per_entity_type(hin_dir: str, output_dir: str,
                        num_positives: int = 500,
                        num_negatives: int = 1000,
                        train_epochs:  int = 100,
                        learning_rate: float = 0.01,
                        entity_types: list = None):
    """
    Run the full meta-path pipeline for every entity type separately,
    mirroring the CTI per-IOC approach.

    Produces one subfolder per entity type under output_dir.
    """
    types_to_run = entity_types if entity_types else ALL_ENTITY_TYPES
    base_dir     = Path(output_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    summary = {}

    for entity_type in types_to_run:
        print("\n" + "=" * 70)
        print(f"  RUNNING FOR ENTITY TYPE: {entity_type}  "
              f"[{LAYER_MAP.get(entity_type, '?')}]")
        print("=" * 70)

        type_output_dir = base_dir / entity_type

        # Decide which path categories to run for this type
        causal_only  = False
        skip_causal  = False
        if entity_type in SIMILARITY_ONLY_TYPES:
            # These types are destinations in causal chains — no causal source paths
            skip_causal = True
            print(f"  Note: {entity_type} is a causal destination. "
                  f"Running similarity + structural paths only.")
        elif entity_type in CAUSAL_SOURCE_TYPES:
            # Risk/policy/region types have rich causal paths
            print(f"  Note: {entity_type} is a causal source. "
                  f"Running all path categories including causal.")

        try:
            pipeline = MetaPathPipeline(hin_dir, str(type_output_dir))
            pipeline.run(
                target_node_type = entity_type,
                num_positives    = num_positives,
                num_negatives    = num_negatives,
                train_epochs     = train_epochs,
                learning_rate    = learning_rate,
                causal_only      = causal_only,
                skip_causal      = skip_causal,
            )
            n_sym    = len(pipeline.sym_similarities)
            n_causal = len(pipeline.causal_similarities)
            summary[entity_type] = {
                "status":            "ok",
                "symmetric_paths":   n_sym,
                "causal_paths":      n_causal,
                "output_dir":        str(type_output_dir),
            }
            print(f"\n  {entity_type}: {n_sym} symmetric + {n_causal} causal similarities saved")

        except Exception as e:
            print(f"\n  ERROR for {entity_type}: {e}")
            summary[entity_type] = {"status": "error", "error": str(e)}

    # Write master summary
    summary_file = base_dir / "run_summary.json"
    with open(summary_file, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("\n" + "=" * 70)
    print("  ALL ENTITY TYPES COMPLETE")
    print("=" * 70)
    print(f"\n  Output tree:")
    for etype, info in summary.items():
        status = "OK" if info["status"] == "ok" else "ERROR"
        sym    = info.get("symmetric_paths", 0)
        cau    = info.get("causal_paths", 0)
        print(f"    {etype:20s}  [{LAYER_MAP.get(etype,'?')}]  "
              f"{status}  sym={sym}  causal={cau}")
    print(f"\n  Master summary -> {summary_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Meta-Path Pipeline v2 - Automobile Supply Chain (per entity type)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run for ALL 11 entity types (mirrors CTI per-IOC approach)
  python metapath_auto.py

  # Single entity type only
  python metapath_auto.py --target-type Supplier

  # Multiple specific types
  python metapath_auto.py --target-type Supplier OEM RiskEvent

  # Causal paths only for risk types
  python metapath_auto.py --target-type RiskEvent PolicyEvent --causal-only

Output structure:
  metapath_out/
  ├── Supplier/
  │   ├── commuting_matrices/
  │   ├── similarities_pathsim/
  │   ├── similarities_directional/
  │   ├── combined_similarity_sym.npz
  │   ├── metapath_weights.json
  │   └── metapath_report.json
  ├── OEM/  ...
  ├── RiskEvent/  ...
  ├── ... (one folder per entity type)
  └── run_summary.json
        """)
    parser.add_argument("--hin-dir",      "-i", default="hin_graph_out",
                        help="HIN output dir (default: hin_graph_out)")
    parser.add_argument("--output",       "-o", default="metapath_out",
                        help="Base output dir (default: metapath_out)")
    parser.add_argument("--target-type",  "-t", nargs="+", default=None,
                        help="Entity type(s) to run. Default: all 11 types. "
                             "E.g. --target-type Supplier OEM RiskEvent")
    parser.add_argument("--num-positives",      type=int,   default=500)
    parser.add_argument("--num-negatives",      type=int,   default=1000)
    parser.add_argument("--epochs",             type=int,   default=100)
    parser.add_argument("--lr",                 type=float, default=0.01)
    parser.add_argument("--causal-only",        action="store_true",
                        help="Run causal paths only for specified types")
    parser.add_argument("--skip-causal",        action="store_true",
                        help="Skip causal paths for specified types")
    args = parser.parse_args()

    # If user gave specific types, run just those; otherwise run all 11
    if args.target_type and len(args.target_type) == 1 and args.target_type[0] != "ALL":
        # Single type with optional causal flags — legacy single-run mode
        single_type = args.target_type[0]
        out_dir     = Path(args.output) / single_type
        MetaPathPipeline(args.hin_dir, str(out_dir)).run(
            target_node_type = single_type,
            num_positives    = args.num_positives,
            num_negatives    = args.num_negatives,
            train_epochs     = args.epochs,
            learning_rate    = args.lr,
            causal_only      = args.causal_only,
            skip_causal      = args.skip_causal,
        )
    else:
        # Multi-type mode (default: all 11)
        types = (
            ALL_ENTITY_TYPES
            if args.target_type is None or args.target_type == ["ALL"]
            else args.target_type
        )
        run_per_entity_type(
            hin_dir       = args.hin_dir,
            output_dir    = args.output,
            num_positives = args.num_positives,
            num_negatives = args.num_negatives,
            train_epochs  = args.epochs,
            learning_rate = args.lr,
            entity_types  = types,
        )
    print("\n  Done.")

if __name__ == "__main__":
    main()