"""B2: Screened-benchmark NPInter release-disjoint hold-out (R1 Major 4).
Uses the 1,525 screened positives split by first NPInter release appearance:
  Train = first_npinter == 3 (352 pairs)
  Val   = first_npinter == 4 (148 pairs)
  Test  = first_npinter == 5 (1,025 pairs)
Evaluates SEAGLMI, SiteGBDT, PairFeat-GBDT, Seed rule, Degree prior, k-mer LR, DeepLMI, SPGNN
under BOTH strict (endpoint-frequency-matched) and standard (uniform) protocols,
with 5 independent negative-pool seeds (seeds 0..4) for uncertainty estimates.
"""
import json, os, sys, time, types
from pathlib import Path
from types import SimpleNamespace

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, "/root/lmi_bench/baselines")
sys.path.insert(0, "/root/lmi_bench/revision/repair_screened_20261024")
if "gensim" not in sys.modules:
    _g = types.ModuleType("gensim")
    _gm = types.ModuleType("gensim.models")
    _gmd = types.ModuleType("gensim.models.doc2vec")
    _gmd.Doc2Vec = object; _gmd.TaggedDocument = object
    _gm.doc2vec = _gmd; _g.models = _gm
    sys.modules["gensim"] = _g; sys.modules["gensim.models"] = _gm; sys.modules["gensim.models.doc2vec"] = _gmd

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import train_runtime as tr
import sea_deterministic_pool_20261025 as sea_pool
import seaglmi2_run as sm
import simple_baselines as sb
import site_utils as su

DATA = Path("/root/autodl-tmp/lmi_data")
OUT = Path("/root/autodl-tmp/rev_outputs/B2_release_disjoint")
OUT.mkdir(parents=True, exist_ok=True)


def sample_negatives(pos_df, ratio, protocol, all_lncs, all_mirnas, forbidden, seed):
    rng = np.random.default_rng(seed)
    pos_l = pos_df["ensg"].to_numpy()
    pos_m = pos_df["mirna_node"].to_numpy()
    n = len(pos_df)
    target = n * ratio
    chosen = set()
    rows = []
    if protocol == "strict":
        for c in range(ratio):
            order = rng.permutation(n)
            for t, idx in enumerate(order):
                m_i, l_i = pos_m[idx], pos_l[idx]
                for _ in range(200):
                    j = int(rng.integers(0, n))
                    cand = (pos_m[j], l_i) if (t + c) % 2 == 0 else (m_i, pos_l[j])
                    if cand not in forbidden and cand not in chosen:
                        chosen.add(cand)
                        rows.append({"mirna_node": cand[0], "ensg": cand[1], "label": 0})
                        break
    else:
        tries = 0
        while len(rows) < target and tries < target * 50:
            tries += 1
            cand = (all_mirnas[int(rng.integers(0, len(all_mirnas)))],
                    all_lncs[int(rng.integers(0, len(all_lncs)))])
            if cand not in forbidden and cand not in chosen:
                chosen.add(cand)
                rows.append({"mirna_node": cand[0], "ensg": cand[1], "label": 0})
    return pd.DataFrame(rows)


def make_site_data_for_split(tr_df, setting_name, raw_access, device):
    d = sm.Data(device)
    obs = raw_access.reindex(pd.MultiIndex.from_tuples(list(zip(tr_df.mirna_node, tr_df.ensg)))).fillna({"sum": 0, "count": 0})
    cnt = int(obs["count"].sum())
    mu = float(obs["sum"].sum()) / cnt if cnt else 0.0
    acc_idx = len(su.TYPES) + su.NUM.index("access")
    for feat, win, rank in d.sites.values():
        miss = feat[:, -1] == 1
        feat[miss, acc_idx] = mu
    miss = raw_access["size"].to_numpy() - raw_access["count"].to_numpy()
    mean = (raw_access["sum"].to_numpy() + miss * mu) / raw_access["size"].to_numpy()
    mx = np.where(raw_access["count"].to_numpy() > 0, raw_access["max"].to_numpy(), mu)
    mx = np.where(miss > 0, np.maximum(mx, mu), mx)
    best = raw_access.best_access_raw.fillna(mu).to_numpy()
    indices = [su.AGG_COLS.index(c) for c in ["acc_mean", "acc_max", "best_access"]]
    for key, a, b, c in zip(list(raw_access.index), mean, mx, best):
        d.agg_idx[key][indices] = [a, b, c]
    X = su.pair_matrix(tr_df, d.agg_idx, d.len, d.agg_def)
    d.agg_mu = X.mean(0)
    d.agg_sd = X.std(0) + 1e-6
    d.set_degrees(tr_df, setting_name)
    return d


def run_spgnn(tr_df, va_df, te_df, device):
    import importlib.util
    spec = importlib.util.spec_from_file_location("spgnn_rd", "/root/lmi_bench/baselines/spgnn_run.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    from torch_geometric.data import Data as PyGData
    from torch_geometric.transforms import NormalizeFeatures
    lt, ls, mt, ms = m.load_nodes()
    names, x = m.node_features(lt, ls, mt, ms)
    idx = {n: i for i, n in enumerate(names)}
    pos = tr_df[tr_df.label == 1]
    e = m.edge_tensor(pos, idx)
    graph = NormalizeFeatures()(PyGData(x=torch.tensor(x, dtype=torch.float), edge_index=torch.cat([e, e.flip(0)], 1))).to(device)
    tr_e = m.edge_tensor(tr_df, idx).to(device)
    tr_y = torch.tensor(tr_df.label.to_numpy(), dtype=torch.float, device=device)
    va_e = m.edge_tensor(va_df, idx).to(device)
    te_e = m.edge_tensor(te_df, idx).to(device)
    torch.manual_seed(42)
    model = m.SGCNet(graph.num_features, 128, 64).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_auc, best_state = -1.0, None
    for ep in range(200):
        model.train()
        opt.zero_grad()
        z = model.encode(graph.x, graph.edge_index)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model.decode(z, tr_e), tr_y)
        loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vp = model.decode(model.encode(graph.x, graph.edge_index), va_e).sigmoid().cpu().numpy()
        vauc = float(roc_auc_score(va_df.label, vp))
        if vauc > best_auc:
            best_auc = vauc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        vp = model.decode(model.encode(graph.x, graph.edge_index), va_e).sigmoid().cpu().numpy()
        tp = model.decode(model.encode(graph.x, graph.edge_index), te_e).sigmoid().cpu().numpy()
    return vp, tp


def main():
    t0 = time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    sea_pool.install()
    dev = torch.device("cuda:0")

    led = pd.read_csv("/root/autodl-tmp/retained_pair_source_ledger.tsv", sep="\t")
    pa = pd.read_csv(DATA / "processed/pairs_all.tsv", sep="\t")
    df = led[["mirna_node", "ensg"]].merge(pa[["mirna_node", "ensg", "first_npinter"]], on=["mirna_node", "ensg"], how="left")
    pos_tr = df[df["first_npinter"] == 3][["mirna_node", "ensg"]].assign(label=1)
    pos_va = df[df["first_npinter"] == 4][["mirna_node", "ensg"]].assign(label=1)
    pos_te = df[df["first_npinter"] == 5][["mirna_node", "ensg"]].assign(label=1)
    print(f"[B2] Screened release-disjoint counts: v3(train)={len(pos_tr)}, v4(val)={len(pos_va)}, v5(test)={len(pos_te)}", flush=True)

    # Universe of all benchmark nodes + all known pairs excluded from negatives
    all_lncs = sorted(led["ensg"].unique())
    all_mirnas = sorted(led["mirna_node"].unique())
    all_known = set(zip(pa["mirna_node"], pa["ensg"]))
    raw_access = pd.read_parquet(tr.ROOT / "feature_preparation/raw_access_by_pair.parquet").set_index(["mirna_node", "ensg"])
    def gc(s): return (s.upper().count("G") + s.upper().count("C")) / max(len(s), 1)

    rows = []
    for protocol in ["strict", "standard"]:
        use_ctx = (protocol == "standard")
        setting_name = "warm_u" if use_ctx else "warm"
        for seed in range(5):
            neg_tr = sample_negatives(pos_tr, 2, protocol, all_lncs, all_mirnas, all_known, 1000 + seed * 10 + 1)
            forb_va = all_known | set(zip(neg_tr.mirna_node, neg_tr.ensg))
            neg_va = sample_negatives(pos_va, 1, protocol, all_lncs, all_mirnas, forb_va, 1000 + seed * 10 + 2)
            forb_te = forb_va | set(zip(neg_va.mirna_node, neg_va.ensg))
            neg_te = sample_negatives(pos_te, 1, protocol, all_lncs, all_mirnas, forb_te, 1000 + seed * 10 + 3)

            tr_df = pd.concat([pos_tr, neg_tr], ignore_index=True)
            va_df = pd.concat([pos_va, neg_va], ignore_index=True)
            te_df = pd.concat([pos_te, neg_te], ignore_index=True)

            d = make_site_data_for_split(tr_df, setting_name, raw_access, dev)

            def add_res(method, vp, tp):
                th = tr.threshold(va_df.label, vp)
                thr = float(th) if isinstance(th, (float, int)) else (np.inf if th == "+inf" else -np.inf)
                rows.append({
                    "protocol": protocol, "seed": seed, "method": method,
                    "n_pos_test": len(pos_te), "n_neg_test": len(neg_te),
                    "val_AUROC": float(roc_auc_score(va_df.label, vp)),
                    "AUROC": float(roc_auc_score(te_df.label, tp)),
                    "AP": float(average_precision_score(te_df.label, tp)),
                    "MCC": float(matthews_corrcoef(te_df.label, tp >= thr)),
                })

            # 1. Seed rule
            add_res("seed_sites", np.asarray(sb.seed_score(va_df)), np.asarray(sb.seed_score(te_df)))
            # 2. Degree prior
            dl, dm = pos_tr.ensg.value_counts(), pos_tr.mirna_node.value_counts()
            dp_fn = lambda x: (np.log1p(x.ensg.map(dl).fillna(0)) + np.log1p(x.mirna_node.map(dm).fillna(0))).to_numpy()
            add_res("degree_prior", dp_fn(va_df), dp_fn(te_df))
            # 3. k-mer LR
            klr = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)).fit(sb.node_features(tr_df), tr_df.label)
            add_res("kmer_lr", klr.predict_proba(sb.node_features(va_df))[:, 1], klr.predict_proba(sb.node_features(te_df))[:, 1])
            # 4. PairFeat-GBDT & SiteGBDT
            def ctx(x, training): return np.concatenate([d.degrees(x, training), d.nbr_feats(x, training), d.expr_feats(x)], 1)
            for mname in ["pairfeat_gbdt", "sitegbdt"]:
                if mname == "sitegbdt":
                    def bx(x):
                        b = su.pair_matrix(x, d.agg_idx, d.len, d.agg_def)
                        e = np.array([[gc(sb.MSEQ[m]), gc(sb.MSEQ[m][1:8]), len(sb.MSEQ[m]), gc(sb.LSEQ[l])]
                                      for m, l in zip(x.mirna_node, x.ensg)], dtype=np.float32)
                        return np.concatenate([b, e], 1)
                else:
                    bx = sb.pair_features
                Xtr, Xv, Xte = bx(tr_df), bx(va_df), bx(te_df)
                if use_ctx:
                    Xtr = np.concatenate([Xtr, ctx(tr_df, True)], 1)
                    Xv = np.concatenate([Xv, ctx(va_df, False)], 1)
                    Xte = np.concatenate([Xte, ctx(te_df, False)], 1)
                gb = HistGradientBoostingClassifier(max_iter=500 if mname == "sitegbdt" else 300,
                                                    learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                                    random_state=0, early_stopping=False).fit(Xtr, tr_df.label)
                if mname == "sitegbdt":
                    trc = [float(roc_auc_score(va_df.label, p[:, 1])) for p in gb.staged_predict_proba(Xv)]
                    gb.set_params(max_iter=int(np.argmax(trc)) + 1).fit(Xtr, tr_df.label)
                add_res(mname, gb.predict_proba(Xv)[:, 1], gb.predict_proba(Xte)[:, 1])

            # 5. SEAGLMI
            class FixedS:
                def __init__(self, *a, **kw): pass
                def sample(self, requested_ratio=1): return neg_tr.copy()
            sm.TrainNegSampler = FixedS
            ns = SimpleNamespace(no_pairmap=False, no_biophys=False, no_global=False, no_attn=False,
                                 no_agg=False, no_sites=False, deg_prior=use_ctx, nbr=use_ctx, expr=use_ctx, coop=use_ctx, neg_ratio=2)
            model, _, _ = sm.train_one({"train": tr_df, "val": va_df}, d, all_known, dev, ns, 7)
            add_res("seaglmi", sm.predict(model, d, va_df)[0], sm.predict(model, d, te_df)[0])

            # 6. SPGNN
            vp_sp, tp_sp = run_spgnn(tr_df, va_df, te_df, dev)
            add_res("spgnn", vp_sp, tp_sp)
            print(f"[B2] {protocol} seed={seed} done", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "B2_release_disjoint_by_seed.tsv", sep="\t", index=False)
    summ = res.groupby(["protocol", "method"], sort=True).agg(
        AUROC_mean=("AUROC", "mean"), AUROC_std=("AUROC", "std"),
        AP_mean=("AP", "mean"), AP_std=("AP", "std"),
        MCC_mean=("MCC", "mean"),
    ).reset_index()
    summ.to_csv(OUT / "B2_release_disjoint_summary.tsv", sep="\t", index=False)
    print(f"\n[B2] RELEASE-DISJOINT DONE in {time.monotonic()-t0:.1f}s:")
    print(summ.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
