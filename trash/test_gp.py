"""
test_gp.py — Tests for genetic.py (alpha signal generator)

Run with:
    python test_gp.py
"""

import sys
import random
import warnings
import importlib
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")

import numpy as np
import pandas as pd

import genetic
importlib.reload(genetic)

from genetic import (
    compute_dc_events, compute_dc_indicators, compute_ta_indicators,
    compute_labels, fitness_function, gp_evolve, gp_evolve_mo,
    dc_gp_alpha, apply_alpha, summarise_dc_events,
    GPTree, CompareNode, LogicNode, TerminalNode,
    DC_UP, DC_DOWN, OS_UP, OS_DOWN,
    _metric_hitrate, _metric_return, _metric_mdd,
    _pareto_dominates, _fast_non_dominated_sort, _crowding_distance,
)

# ─────────────────────────────────────────────────────────────
PASS = "✓ PASS"
FAIL = "✗ FAIL"
THETA = 0.02

_all_passed = True


def check(name: str, condition: bool, detail: str = "") -> bool:
    global _all_passed
    status = PASS if condition else FAIL
    msg = f"  {status}  {name}"
    if detail:
        msg += f"  [{detail}]"
    print(msg)
    if not condition:
        _all_passed = False
    return condition


def load_data(n: int = 1000) -> pd.DataFrame:
    """Load the last n rows of data1day.csv."""
    df = pd.read_csv("data1day.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    return df.tail(n).reset_index(drop=True)


def make_features(data):
    dc = compute_dc_indicators(data, theta=THETA)
    ta = compute_ta_indicators(data)
    return pd.concat([dc, ta], axis=1).values


# ============================================================
# TEST 1 — DC Event Detection
# ============================================================

def test_dc_events():
    print("\n[1] DC Event Detection")
    data = load_data()
    prices = data["Close"].values.astype(float)

    events = compute_dc_events(prices, theta=THETA)
    unique = set(int(e) for e in events)

    check("events length matches prices", len(events) == len(prices))
    check("all 4 event types present", unique == {DC_UP, DC_DOWN, OS_UP, OS_DOWN},
          f"found {unique}")
    check("no zero labels", 0 not in unique)


# ============================================================
# TEST 2 — DC Indicators
# ============================================================

def test_dc_indicators():
    print("\n[2] DC Indicators")
    data = load_data()
    dc = compute_dc_indicators(data, theta=THETA)

    check("28 DC indicator columns", dc.shape[1] == 28, f"got {dc.shape[1]}")
    check("normalised to [0, 1] (max)", float(dc.max().max()) <= 1.0 + 1e-6)
    check("normalised to [0, 1] (min)", float(dc.min().min()) >= -1e-6)
    check("no NaN values", not dc.isna().any().any())


# ============================================================
# TEST 3 — TA Indicators
# ============================================================

def test_ta_indicators():
    print("\n[3] TA Indicators")
    data = load_data()
    ta = compute_ta_indicators(data)

    check("28 TA indicator columns", ta.shape[1] == 28, f"got {ta.shape[1]}")
    check("normalised to [0, 1] (max)", float(ta.max().max()) <= 1.0 + 1e-6)
    check("normalised to [0, 1] (min)", float(ta.min().min()) >= -1e-6)
    check("no NaN values", not ta.isna().any().any())


# ============================================================
# TEST 4 — GP Tree  (predict → ±1)
# ============================================================

def test_gp_tree():
    print("\n[4] GP Tree — predict returns ±1")
    data = load_data()
    feat = make_features(data)

    # Simple compare tree
    tree = GPTree(CompareNode(">", TerminalNode(0), TerminalNode(1)))
    sig = tree.predict(feat)

    check("signal length matches data", len(sig) == len(feat))
    check("signals are +1 or -1 only", set(sig).issubset({1, -1}))
    check("at least some Long  signals", (sig == 1).sum() > 0)
    check("at least some Short signals", (sig == -1).sum() > 0)

    # Logic tree
    logic_tree = GPTree(
        LogicNode("AND",
                  CompareNode(">", TerminalNode(0), TerminalNode(None, 0.3)),
                  CompareNode("<", TerminalNode(1), TerminalNode(None, 0.7)))
    )
    sig2 = logic_tree.predict(feat)
    check("logic tree also returns ±1", set(sig2).issubset({1, -1}))


# ============================================================
# TEST 5 — compute_labels
# ============================================================

def test_compute_labels():
    print("\n[5] compute_labels")
    data = load_data()

    # N-bar horizon
    for hz in (1, 3, 5):
        lbl = compute_labels(data, horizon=hz, theta=THETA)
        check(f"horizon={hz}: values ±1 only",
              lbl.dropna().isin([1, -1]).all(),
              f"unique={lbl.dropna().unique()[:4]}")
        # Last hz bars must be NaN (no future price)
        check(f"horizon={hz}: tail {hz} bars are NaN",
              lbl.iloc[-hz:].isna().all(),
              f"tail={lbl.iloc[-hz:].values}")

    # OS horizon
    lbl_os = compute_labels(data, horizon="OS", theta=THETA)
    check("horizon='OS': values ±1 or NaN",
          lbl_os.dropna().isin([1, -1]).all())
    check("horizon='OS': at least some labels",
          lbl_os.notna().sum() > 10,
          f"valid={lbl_os.notna().sum()}")


# ============================================================
# TEST 6 — Fitness Function (IC)
# ============================================================

def test_fitness_function():
    print("\n[6] Fitness Function — IC = 2×(HitRate − 0.5)")
    data = load_data()
    feat = make_features(data)

    lbl = compute_labels(data, horizon=1, theta=THETA)
    valid = ~lbl.isna()
    feat_v  = feat[valid.values]
    label_v = lbl.values[valid.values].astype(int)

    # Normal tree
    tree = GPTree(CompareNode("<", TerminalNode(3), TerminalNode(None, 0.7)))
    ic   = fitness_function(tree, feat_v, label_v)
    check("IC is a float",         isinstance(ic, float))
    check("IC in [-1, 1]",         -1.0 <= ic <= 1.0, f"IC={ic:.4f}")

    # Perfect oracle: signal == label → IC should be 1
    class PerfectTree:
        def predict(self, f): return label_v.copy()
    ic_perfect = fitness_function(PerfectTree(), feat_v, label_v)
    check("perfect predictor → IC=1.0", ic_perfect == 1.0, f"IC={ic_perfect}")

    # Inverse oracle → IC should be -1
    class InverseTree:
        def predict(self, f): return -label_v.copy()
    ic_inv = fitness_function(InverseTree(), feat_v, label_v)
    check("inverse predictor → IC=-1.0", ic_inv == -1.0, f"IC={ic_inv}")

    # Empty labels (pass empty features + empty labels)
    ic_empty = fitness_function(tree, feat_v[:0], np.array([], dtype=int))
    check("empty labels → IC=-1.0", ic_empty == -1.0)


# ============================================================
# TEST 7 — GP Evolution diversity
# ============================================================

def test_gp_evolve():
    print("\n[7] GP Evolution — IC Diversity")
    random.seed(0); np.random.seed(0)

    data = load_data(500)
    feat = make_features(data)
    lbl  = compute_labels(data, horizon=1, theta=THETA)
    valid = ~lbl.isna()
    feat_v  = feat[valid.values]
    label_v = lbl.values[valid.values].astype(int)

    pop, fits = gp_evolve(
        features     = feat_v,
        labels       = label_v,
        n_indicators = feat.shape[1],
        pop_size     = 10,
        n_gen        = 5,
        max_depth    = 4,
        verbose      = False,
    )

    check("pop has correct size",          len(pop) == 10)
    check("fits has correct size",         len(fits) == 10)
    check("all ICs in [-1, 1]",            all(-1.0 <= f <= 1.0 for f in fits))
    check("best >= worst",                 fits[0] >= fits[-1])
    check("best tree is a GPTree",         isinstance(pop[0], GPTree))

    print(f"  Best IC:  {fits[0]:+.4f}")
    print(f"  Worst IC: {fits[-1]:+.4f}")
    print(f"  Best tree: {pop[0]}")


# ============================================================
# TEST 8 — NSGA-II Utility Functions
# ============================================================

def test_nsga2_utilities():
    print("\n[8] NSGA-II Utility Functions")

    # _pareto_dominates
    check("a dominates b (better on all)",   _pareto_dominates([1.0, 2.0], [0.5, 1.5]))
    check("a does NOT dominate equal",       not _pareto_dominates([1.0, 2.0], [1.0, 2.0]))
    check("a does NOT dominate when worse",  not _pareto_dominates([1.0, 1.0], [0.5, 1.5]))
    check("different objectives domination", _pareto_dominates([0.8, 0.5], [0.7, 0.4]))

    # _fast_non_dominated_sort
    scores2d = [[0.9, 0.8], [0.5, 0.5], [0.7, 0.7], [0.3, 0.3]]
    fronts = _fast_non_dominated_sort(scores2d)
    check("at least one front produced",     len(fronts) >= 1)
    # The best solution [0.9, 0.8] dominates all others → should be in front 0 alone
    check("Pareto-best solution in front-0", 0 in fronts[0])
    check("worst solution NOT in front-0",   3 not in fronts[0])

    # _crowding_distance
    front = [0, 1, 2]
    scores_cd = [[0.9, 0.1], [0.5, 0.5], [0.1, 0.9]]
    cd = _crowding_distance(scores_cd, front)
    check("crowding distances computed for all",  len(cd) == len(front))
    check("boundary solutions get inf distance",  cd[0] == float('inf') and cd[-1] == float('inf'))
    check("interior solution has finite distance", cd[1] < float('inf'))


# ============================================================
# TEST 9 — Objective Metrics
# ============================================================

def test_objective_metrics():
    print("\n[9] Objective Metrics — HitRate, Return, MDD")
    random.seed(42); np.random.seed(42)

    data = load_data(300)
    feat = make_features(data)
    lbl  = compute_labels(data, horizon=1, theta=THETA)
    valid = ~lbl.isna()
    feat_v   = feat[valid.values]
    label_v  = lbl.values[valid.values].astype(int)
    prices_v = data["Close"].values[valid.values]
    n_days   = int(valid.sum())

    tree = GPTree(CompareNode(">", TerminalNode(0), TerminalNode(1)))

    # HitRate metric
    hr = _metric_hitrate(tree, feat_v, label_v)
    check("HitRate metric returns float",  isinstance(hr, float))
    check("HitRate IC in [-1, 1]",         -1.0 <= hr <= 1.0, f"HR={hr:.4f}")

    # Return metric
    ret = _metric_return(tree, feat_v, prices_v, n_days)
    check("Return metric returns float",   isinstance(ret, float))
    print(f"  Annualised return: {ret:+.2f}%")

    # MDD metric (returned as negative)
    neg_mdd = _metric_mdd(tree, feat_v, prices_v)
    check("MDD metric returns float",       isinstance(neg_mdd, float))
    check("MDD metric is <= 0 (negated)",   neg_mdd <= 0.0, f"neg_mdd={neg_mdd:.4f}")
    print(f"  Max Drawdown: {-neg_mdd:.2f}%   (neg MDD = {neg_mdd:.4f})")


# ============================================================
# TEST 10 — gp_evolve_mo (NSGA-II) — basic structure
# ============================================================

def test_gp_evolve_mo():
    print("\n[10] gp_evolve_mo — NSGA-II Multi-Objective")
    random.seed(7); np.random.seed(7)

    data = load_data(400)
    feat = make_features(data)
    lbl  = compute_labels(data, horizon=1, theta=THETA)
    valid = ~lbl.isna()
    feat_v   = feat[valid.values]
    label_v  = lbl.values[valid.values].astype(int)
    prices_v = data["Close"].values[valid.values]
    n_days   = int(valid.sum())
    n_ind    = feat.shape[1]

    objectives = {"hit_rate": True, "return": True, "mdd": False}

    pareto_pop, pareto_scores = gp_evolve_mo(
        features     = feat_v,
        labels       = label_v,
        prices       = prices_v,
        n_days       = n_days,
        n_indicators = n_ind,
        objectives   = objectives,
        pop_size     = 10,
        n_gen        = 5,
        max_depth    = 4,
        verbose      = False,
    )

    check("pareto_pop is non-empty",              len(pareto_pop) > 0)
    check("pareto_scores same length as pop",     len(pareto_scores) == len(pareto_pop))
    check("each score has 2 values (HR+Ret)",     all(len(s) == 2 for s in pareto_scores))
    check("all solutions are GPTree",             all(isinstance(t, GPTree) for t in pareto_pop))

    # Verify no solution in Pareto front is dominated by another
    dominated = False
    for i, si in enumerate(pareto_scores):
        for j, sj in enumerate(pareto_scores):
            if i != j and _pareto_dominates(sj, si):
                dominated = True
                break
    check("no Pareto solution is dominated",      not dominated)

    print(f"  Pareto front size: {len(pareto_pop)}")
    for i, (t, s) in enumerate(zip(pareto_pop, pareto_scores)):
        print(f"    [{i}] HR={s[0]:+.4f}  Ret={s[1]:+.2f}%")


# ============================================================
# TEST 11 — dc_gp_alpha: Pareto DataFrame structure
# ============================================================

def test_alpha_dataframe_structure():
    print("\n[11] dc_gp_alpha — Pareto DataFrame Structure")
    random.seed(42); np.random.seed(42)

    data = load_data(500)
    params = {
        "theta"      : THETA,
        "horizon"    : 1,
        "pop_size"   : 10,
        "n_gen"      : 5,
        "train_frac" : 0.7,
        "verbose"    : False,
        "obj_hit_rate": True,
        "obj_return" : True,
        "obj_mdd"    : False,
    }
    result = dc_gp_alpha(data, params)

    check("result is a DataFrame",               isinstance(result, pd.DataFrame))
    check("'hit_rate' column exists",             "hit_rate" in result.columns)
    check("'return_pct' column exists",           "return_pct" in result.columns)
    check("'mdd_pct' column exists",              "mdd_pct" in result.columns)
    check("'tree_repr' column exists",            "tree_repr" in result.columns)
    check("'alpha' column exists",                "alpha" in result.columns)
    check("at least one Pareto solution",         len(result) > 0)
    check("hit_rate in [-1, 1]",
          result["hit_rate"].between(-1.0, 1.0).all(),
          f"range=[{result['hit_rate'].min():.4f}, {result['hit_rate'].max():.4f}]")
    check("mdd_pct >= 0",
          (result["mdd_pct"] >= 0).all(),
          f"min={result['mdd_pct'].min():.4f}")
    # alpha column holds lists of the same length as the data
    alpha_lens = [len(a) for a in result["alpha"]]
    check("alpha list length == data length",     all(l == len(data) for l in alpha_lens))
    check("alpha values ∈ {-1, +1}",
          all(set(a).issubset({-1, 1}) for a in result["alpha"]))

    print(f"  Pareto front size: {len(result)}")
    print(result[["hit_rate", "return_pct", "mdd_pct"]].to_string(index=True))


# ============================================================
# TEST 12 — dc_gp_alpha: All Single-Objective Combinations
# ============================================================

def test_alpha_single_objectives():
    print("\n[12] dc_gp_alpha — Single-Objective Fallbacks")
    random.seed(1); np.random.seed(1)

    data = load_data(400)
    base = {
        "theta": THETA, "horizon": 1,
        "pop_size": 8, "n_gen": 4,
        "train_frac": 0.7, "verbose": False,
    }

    # Only HitRate
    r_hr = dc_gp_alpha(data, {**base,
        "obj_hit_rate": True, "obj_return": False, "obj_mdd": False})
    check("HR-only: exactly 1 row",     len(r_hr) == 1, f"rows={len(r_hr)}")
    check("HR-only: alpha length ok",   len(r_hr["alpha"].iloc[0]) == len(data))

    # Only Return
    r_ret = dc_gp_alpha(data, {**base,
        "obj_hit_rate": False, "obj_return": True, "obj_mdd": False})
    check("Ret-only: exactly 1 row",    len(r_ret) == 1, f"rows={len(r_ret)}")

    # Only MDD
    r_mdd = dc_gp_alpha(data, {**base,
        "obj_hit_rate": False, "obj_return": False, "obj_mdd": True})
    check("MDD-only: exactly 1 row",    len(r_mdd) == 1, f"rows={len(r_mdd)}")

    print(f"  HR-only  hit_rate={r_hr['hit_rate'].iloc[0]:+.4f}")
    print(f"  Ret-only return_pct={r_ret['return_pct'].iloc[0]:+.2f}%")
    print(f"  MDD-only mdd_pct={r_mdd['mdd_pct'].iloc[0]:.2f}%")


# ============================================================
# TEST 13 — dc_gp_alpha: All Multi-Objective Combinations
# ============================================================

def test_alpha_multi_objectives():
    print("\n[13] dc_gp_alpha — Multi-Objective Combinations")
    random.seed(3); np.random.seed(3)

    data = load_data(400)
    base = {
        "theta": THETA, "horizon": 1,
        "pop_size": 10, "n_gen": 5,
        "train_frac": 0.7, "verbose": False,
    }

    combos = [
        ("HR+Ret",      {"obj_hit_rate": True,  "obj_return": True,  "obj_mdd": False}),
        ("HR+MDD",      {"obj_hit_rate": True,  "obj_return": False, "obj_mdd": True}),
        ("Ret+MDD",     {"obj_hit_rate": False, "obj_return": True,  "obj_mdd": True}),
        ("HR+Ret+MDD",  {"obj_hit_rate": True,  "obj_return": True,  "obj_mdd": True}),
    ]

    for label, obj_flags in combos:
        r = dc_gp_alpha(data, {**base, **obj_flags})
        check(f"{label}: result is DataFrame",   isinstance(r, pd.DataFrame))
        check(f"{label}: at least 1 solution",   len(r) > 0, f"rows={len(r)}")
        check(f"{label}: alpha values ∈ {{-1,+1}}",
              all(set(a).issubset({-1, 1}) for a in r["alpha"]))
        print(f"  {label}: Pareto size={len(r)}  "
              f"HR=[{r['hit_rate'].min():+.3f},{r['hit_rate'].max():+.3f}]  "
              f"Ret%=[{r['return_pct'].min():+.1f},{r['return_pct'].max():+.1f}]")


# ============================================================
# TEST 14 — dc_gp_alpha: Direction Filters
# ============================================================

def test_alpha_direction():
    print("\n[14] dc_gp_alpha — Direction Filtering")
    random.seed(5); np.random.seed(5)

    data = load_data(400)
    base = {
        "theta": THETA, "horizon": 1,
        "pop_size": 8, "n_gen": 4,
        "train_frac": 0.7, "verbose": False,
        "obj_hit_rate": True, "obj_return": True, "obj_mdd": False,
    }

    # direction='both' → ±1
    r_both = dc_gp_alpha(data, {**base, "direction": "both"})
    alphas_both = r_both["alpha"].iloc[0]
    check("both: alpha ∈ {-1, +1}",
          set(alphas_both).issubset({-1, 1}))
    check("both: has long  signals", 1 in alphas_both)
    check("both: has short signals", -1 in alphas_both)

    # direction='long' → {0, +1}
    r_long = dc_gp_alpha(data, {**base, "direction": "long"})
    alphas_long = r_long["alpha"].iloc[0]
    check("long: alpha ∈ {0, +1}",
          set(alphas_long).issubset({0, 1}))
    check("long: no short signals", -1 not in set(alphas_long))

    # direction='short' → {-1, 0}
    r_short = dc_gp_alpha(data, {**base, "direction": "short"})
    alphas_short = r_short["alpha"].iloc[0]
    check("short: alpha ∈ {-1, 0}",
          set(alphas_short).issubset({-1, 0}))
    check("short: no long signals",  1 not in set(alphas_short))


# ============================================================
# TEST 15 — dc_gp_alpha: Different Horizons
# ============================================================

def test_alpha_horizons():
    print("\n[15] dc_gp_alpha — Prediction Horizons")
    random.seed(9); np.random.seed(9)

    data = load_data(500)
    base = {
        "theta": THETA,
        "pop_size": 8, "n_gen": 4,
        "train_frac": 0.7, "verbose": False,
        "obj_hit_rate": True, "obj_return": False, "obj_mdd": False,
    }

    # horizon=1
    r1 = dc_gp_alpha(data, {**base, "horizon": 1})
    check("horizon=1: at least 1 row",    len(r1) >= 1)
    check("horizon=1: alpha len=data",    len(r1["alpha"].iloc[0]) == len(data))

    # horizon=5
    r5 = dc_gp_alpha(data, {**base, "horizon": 5})
    check("horizon=5: at least 1 row",    len(r5) >= 1)

    # horizon='OS'
    ros = dc_gp_alpha(data, {**base, "horizon": "OS"})
    check("horizon='OS': at least 1 row", len(ros) >= 1)
    check("horizon='OS': alpha len=data", len(ros["alpha"].iloc[0]) == len(data))

    print(f"  horizon=1  HR={r1['hit_rate'].iloc[0]:+.4f}")
    print(f"  horizon=5  HR={r5['hit_rate'].iloc[0]:+.4f}")
    print(f"  horizon=OS HR={ros['hit_rate'].iloc[0]:+.4f}")


# ============================================================
# TEST 16 — apply_alpha
# ============================================================

def test_apply_alpha():
    print("\n[16] apply_alpha — Augment DataFrame")
    random.seed(11); np.random.seed(11)

    data = load_data(400)
    params = {
        "theta": THETA, "horizon": 1,
        "pop_size": 8, "n_gen": 4,
        "train_frac": 0.7, "verbose": False,
        "obj_hit_rate": True, "obj_return": True, "obj_mdd": False,
    }
    pareto_df = dc_gp_alpha(data, params)

    # Apply best (first) solution
    out = apply_alpha(pareto_df, data, solution_idx=0)
    check("apply_alpha returns DataFrame",    isinstance(out, pd.DataFrame))
    check("same length as input",             len(out) == len(data))
    check("'alpha' column added",             "alpha" in out.columns)
    check("'hit_rate' column added",          "hit_rate" in out.columns)
    check("'return_pct' column added",        "return_pct" in out.columns)
    check("'mdd_pct' column added",           "mdd_pct" in out.columns)
    check("alpha values ∈ {-1, +1}",
          set(out["alpha"]).issubset({-1, 1}))

    # Scalar metrics match pareto_df row 0
    check("hit_rate matches pareto row 0",
          out["hit_rate"].iloc[0] == pareto_df["hit_rate"].iloc[0])

    # Apply last solution (if > 1)
    if len(pareto_df) > 1:
        out_last = apply_alpha(pareto_df, data, solution_idx=len(pareto_df) - 1)
        check("last solution applies correctly",  len(out_last) == len(data))

    # Out-of-range index should raise
    raised = False
    try:
        apply_alpha(pareto_df, data, solution_idx=999)
    except IndexError:
        raised = True
    check("out-of-range index raises IndexError", raised)


# ============================================================
# TEST 17 — summarise_dc_events
# ============================================================

def test_summarise_dc_events():
    print("\n[17] summarise_dc_events")
    data = load_data()

    summary = summarise_dc_events(data, theta=THETA)
    needed_cols = {"start_idx", "end_idx", "event_type", "duration",
                   "start_price", "end_price"}
    check("returns a DataFrame",              isinstance(summary, pd.DataFrame))
    check("has required columns",             needed_cols.issubset(set(summary.columns)))
    check("at least one row",                 len(summary) > 0)
    check("event_type values valid",
          summary["event_type"].isin(["DC_UP", "DC_DOWN", "OS_UP", "OS_DOWN"]).all())
    check("durations >= 1",                   (summary["duration"] >= 1).all())

    # Consecutive segments should cover all bars
    total_bars = sum(summary["duration"])
    check("segments cover all data bars",     total_bars == len(data),
          f"total={total_bars}  data={len(data)}")
    print(f"  Segments: {len(summary)}  events: {summary['event_type'].value_counts().to_dict()}")


# ============================================================
# TEST 18 — dc_gp_alpha: Reproducibility (same seed → same result)
# ============================================================

def test_alpha_reproducibility():
    print("\n[18] dc_gp_alpha — Reproducibility")

    data = load_data(300)
    params = {
        "theta": THETA, "horizon": 1, "seed": 42,
        "pop_size": 8, "n_gen": 4,
        "train_frac": 0.7, "verbose": False,
        "obj_hit_rate": True, "obj_return": False, "obj_mdd": False,
    }

    r1 = dc_gp_alpha(data, params)
    r2 = dc_gp_alpha(data, params)

    check("same number of Pareto solutions", len(r1) == len(r2))
    check("same hit_rate values",
          list(r1["hit_rate"]) == list(r2["hit_rate"]),
          f"r1={list(r1['hit_rate'])[:3]}  r2={list(r2['hit_rate'])[:3]}")
    check("same alpha signals",
          all(a1 == a2 for a1, a2 in zip(r1["alpha"].iloc[0], r2["alpha"].iloc[0])))


# ============================================================
# TEST 19 — dc_gp_alpha: Must raise when no objectives enabled
# ============================================================

def test_alpha_no_objectives_raises():
    print("\n[19] dc_gp_alpha — No Objectives Raises ValueError")
    data = load_data(200)
    params = {
        "theta": THETA, "horizon": 1,
        "pop_size": 8, "n_gen": 3, "verbose": False,
        "obj_hit_rate": False, "obj_return": False, "obj_mdd": False,
    }
    raised = False
    try:
        dc_gp_alpha(data, params)
    except ValueError:
        raised = True
    check("ValueError raised when no objectives", raised)


# ============================================================
# SIGNAL DECODER & STRATEGY UTILITIES
# ============================================================

import re


def get_feature_names(data: pd.DataFrame, theta: float = 0.01) -> list:
    """
    Return the ordered list of feature column names exactly as dc_gp_alpha() builds them.

    The feature matrix is built in dc_gp_alpha() as:
        feature_cols = [c for c in df.columns if c.startswith("dc_") or c.startswith("ta_")]

    Because columns are added in order — DC indicators first, then TA indicators —
    the resulting index mapping is:
        X[0]  … X[27]  → 28 DC indicators  (dc_TMV, dc_OSV, …, dc_AT_50)
        X[28] … X[55]  → 28 TA indicators  (ta_RSI_7, …, ta_Chaikin)

    Parameters
    ----------
    data  : OHLCV DataFrame (same one passed to dc_gp_alpha).
    theta : DC threshold (must match the one used during evolution).

    Returns
    -------
    list of str, length 56.
    """
    df = data.copy()

    dc_df = compute_dc_indicators(df, theta=theta)
    ta_df = compute_ta_indicators(df)

    for col in dc_df.columns:
        df[f"dc_{col}"] = dc_df[col].values
    for col in ta_df.columns:
        df[f"ta_{col}"] = ta_df[col].values

    feature_cols = [c for c in df.columns if c.startswith("dc_") or c.startswith("ta_")]
    return feature_cols


def decode_gp_signal(tree_repr: str, data: pd.DataFrame, theta: float = 0.01) -> str:
    """
    Replace every ``X[k]`` token in *tree_repr* with the real indicator name.

    Parameters
    ----------
    tree_repr : str
        The string representation of a GP tree as returned by dc_gp_alpha(),
        e.g. ``"IF (X[52] < X[18]) THEN Long(+1) ELSE Short(-1)"``.
    data  : pd.DataFrame
        OHLCV DataFrame (the same one passed to dc_gp_alpha).
    theta : float
        DC threshold used during evolution.

    Returns
    -------
    str  — human-readable decoded signal, e.g.:
        ``"IF (ta_ROC_10 < dc_CDC_10) THEN Long(+1) ELSE Short(-1)"``
    """
    names = get_feature_names(data, theta=theta)

    def _replace(match):
        idx = int(match.group(1))
        if 0 <= idx < len(names):
            return names[idx]
        return match.group(0)          # leave unchanged if out of range

    return re.sub(r"X\[(\d+)\]", _replace, tree_repr)


def get_feature_index_table(data: pd.DataFrame, theta: float = 0.01) -> pd.DataFrame:
    """
    Return a DataFrame mapping every X[k] index to its feature name and group.

    Columns: index (int), token (str), name (str), group (str)
    """
    names = get_feature_names(data, theta=theta)
    rows = []
    for k, name in enumerate(names):
        group = "DC" if name.startswith("dc_") else "TA"
        rows.append({"index": k, "token": f"X[{k}]", "name": name, "group": group})
    return pd.DataFrame(rows)


def gp_strategy(
    data: pd.DataFrame,
    pareto_df: pd.DataFrame,
    solution_idx: int = 0,
    theta: float = 0.01,
) -> pd.DataFrame:
    """
    Apply a GP Pareto-front solution as a trading strategy on *data*.

    Steps
    -----
    1. Decode the alpha signal (replace X[k] with indicator names).
    2. Copy the alpha array from the Pareto row into a ``pos`` column on *data*.
    3. Print a summary: decoded rule, training metrics, signal distribution.

    Parameters
    ----------
    data         : OHLCV DataFrame (same one used in dc_gp_alpha).
    pareto_df    : DataFrame returned by dc_gp_alpha.
    solution_idx : which Pareto row to use (0 = best crowding-distance solution).
    theta        : DC threshold used during evolution.

    Returns
    -------
    data.copy() with an added ``pos`` column (±1 Long/Short signal).
    """
    if solution_idx >= len(pareto_df):
        raise IndexError(
            f"solution_idx {solution_idx} is out of range; "
            f"Pareto front has {len(pareto_df)} solutions."
        )

    row = pareto_df.iloc[solution_idx]

    # ── Decode the rule ────────────────────────────────────────
    raw_repr = row["tree_repr"]
    decoded  = decode_gp_signal(raw_repr, data, theta=theta)

    # ── Apply signals ──────────────────────────────────────────
    alpha = list(row["alpha"])
    if len(alpha) != len(data):
        raise ValueError(
            f"Alpha length {len(alpha)} != data length {len(data)}. "
            "Make sure you pass the same DataFrame used in dc_gp_alpha."
        )

    out = data.copy()
    out["pos"] = alpha

    # ── Print summary ──────────────────────────────────────────
    n_long  = sum(1 for x in alpha if x ==  1)
    n_short = sum(1 for x in alpha if x == -1)
    n_flat  = sum(1 for x in alpha if x ==  0)

    print("=" * 70)
    print(f"  GP Strategy — Pareto solution #{solution_idx}")
    print("=" * 70)
    print(f"\n  Raw signal  : {raw_repr}")
    print(f"  Decoded     : {decoded}")
    print(f"\n  Training metrics:")
    print(f"    HitRate (IC) : {row['hit_rate']:+.4f}")
    print(f"    Return (ann) : {row['return_pct']:+.2f}%")
    print(f"    MDD          : {row['mdd_pct']:.2f}%")
    print(f"\n  Signal distribution over full data ({len(alpha)} bars):")
    print(f"    Long  (+1) : {n_long:6d}  ({100*n_long/len(alpha):.1f}%)")
    print(f"    Short (-1) : {n_short:6d}  ({100*n_short/len(alpha):.1f}%)")
    if n_flat:
        print(f"    Flat   (0) : {n_flat:6d}  ({100*n_flat/len(alpha):.1f}%)")
    print("=" * 70)

    return out


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  test_gp.py — DC + GP Alpha Signal Tests (Multi-Objective)")
    print("=" * 60)

    tests = [
        # test_dc_events,
        # test_dc_indicators,
        # test_ta_indicators,
        # test_gp_tree,
        # test_compute_labels,
        # test_fitness_function,
        # test_gp_evolve,
        # test_nsga2_utilities,
        # test_objective_metrics,
        # test_gp_evolve_mo,
        # test_alpha_dataframe_structure,
        # test_alpha_single_objectives,
        # test_alpha_multi_objectives,
        # test_alpha_direction,
        # test_alpha_horizons,
        test_apply_alpha,
        # test_summarise_dc_events,
        # test_alpha_reproducibility,
        # test_alpha_no_objectives_raises,
    ]

    passed = failed = 0
    for t in tests:
        try:
            t()
            passed += 1
        except Exception as e:
            import traceback
            print(f"  {FAIL}  {t.__name__} raised: {e}")
            traceback.print_exc()
            failed += 1

    print()
    print("=" * 60)
    print(f"  Results: {passed} passed,  {failed} failed")
    print("=" * 60)
