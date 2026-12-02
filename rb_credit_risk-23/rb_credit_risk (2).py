"""
Rule-based AI for credit risk classification (German-credit style dataset).

Systems implemented from scratch (NumPy/pandas only):
  1. ExpertCF   - hand-crafted knowledge base with certainty factors and three
                  conflict-resolution strategies (MYCIN CF combination, majority vote,
                  strongest-rule-wins)
  2. FuzzyRBS   - Sugeno-style fuzzy rule-based system with trapezoidal memberships
  3. SeqCover   - CN2/RIPPER-style sequential-covering rule induction (decision list)
Reference (not rule-based "from scratch"): depth-limited decision tree (rules = leaves),
logistic regression and random forest as black-box / statistical baselines.

Evaluation: 10 x repeated stratified GROUP 5-fold CV (duplicate profiles kept together) on training_data.csv (labels exist only there).
test_data.csv has no Risk column, so it is used only to demonstrate deployment/explanations.

Run:  python rb_credit_risk.py
"""
import json, os, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, roc_curve

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = HERE
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)
SEED = 42

# ----------------------------------------------------------------------------- data
tr = pd.read_csv(os.path.join(DATA, "training_data.csv"))
te = pd.read_csv(os.path.join(DATA, "test_data.csv"))
FEATS = ["Age", "Job", "Housing", "Saving accounts", "Checking account",
         "Credit amount", "Duration", "Purpose"]          # Sex deliberately excluded (fair lending)


def prep(df):
    X = df[FEATS].copy()
    X["Saving accounts"] = X["Saving accounts"].fillna("none")      # NA == no/unknown account
    X["Checking account"] = X["Checking account"].fillna("none")
    X["Job"] = "job" + X["Job"].astype(str)
    return X.reset_index(drop=True)


X = prep(tr)
y = (tr["Risk"] == "bad").values.astype(int)                         # positive class = bad risk
Xte = prep(te)
sex = tr["Sex"].values
CATS = ["Job", "Housing", "Saving accounts", "Checking account", "Purpose"]
NUMS = ["Age", "Credit amount", "Duration"]
_all = pd.concat([X, Xte])
DUM = pd.get_dummies(_all, columns=CATS).astype(float)
Xd, Xte_d = DUM.iloc[:len(X)].reset_index(drop=True), DUM.iloc[len(X):].reset_index(drop=True)


# ----------------------------------------------------------------------------- 1. expert KB
def build_rules():
    """(id, description, condition(df)->bool array, certainty factor, tag).
    CF > 0 supports BAD risk, CF < 0 supports GOOD risk."""
    R = []
    add = lambda i, d, f, cf, tag="core": R.append((i, d, f, cf, tag))
    add("C1", "Checking = little", lambda d: d["Checking account"] == "little", .35)
    add("C2", "Checking = moderate", lambda d: d["Checking account"] == "moderate", .10)
    add("C3", "Checking = rich", lambda d: d["Checking account"] == "rich", -.35)
    add("C4", "No checking account", lambda d: d["Checking account"] == "none", -.45, "missing")
    add("S1", "Savings = little", lambda d: d["Saving accounts"] == "little", .15)
    add("S2", "Savings = quite rich", lambda d: d["Saving accounts"] == "quite rich", -.25)
    add("S3", "Savings = rich", lambda d: d["Saving accounts"] == "rich", -.30)
    add("S4", "No savings info", lambda d: d["Saving accounts"] == "none", -.10, "missing")
    add("D1", "Duration > 36m", lambda d: d["Duration"] > 36, .35)
    add("D2", "24m < Duration <= 36m", lambda d: (d["Duration"] > 24) & (d["Duration"] <= 36), .15)
    add("D3", "Duration <= 12m", lambda d: d["Duration"] <= 12, -.25)
    add("A1", "Amount > 7500", lambda d: d["Credit amount"] > 7500, .30)
    add("A2", "Amount < 1500", lambda d: d["Credit amount"] < 1500, -.15)
    add("H1", "Owns home", lambda d: d["Housing"] == "own", -.15)
    add("H2", "Rents", lambda d: d["Housing"] == "rent", .10)
    add("H3", "Free housing", lambda d: d["Housing"] == "free", .15)
    add("G1", "Age < 25", lambda d: d["Age"] < 25, .20)
    add("G2", "Age >= 45", lambda d: d["Age"] >= 45, -.10)
    add("P1", "Purpose in {vacation/others, education}",
        lambda d: d["Purpose"].isin(["vacation/others", "education"]), .15)
    add("P2", "Purpose = radio/TV", lambda d: d["Purpose"] == "radio/TV", -.15)
    add("J1", "Unskilled non-resident (Job 0)", lambda d: d["Job"] == "job0", .10)
    add("X1", "Checking little AND savings little",
        lambda d: (d["Checking account"] == "little") & (d["Saving accounts"] == "little"), .30, "interaction")
    add("X2", "Duration > 24m AND amount > 5000",
        lambda d: (d["Duration"] > 24) & (d["Credit amount"] > 5000), .30, "interaction")
    add("X3", "Checking little AND duration > 24m",
        lambda d: (d["Checking account"] == "little") & (d["Duration"] > 24), .25, "interaction")
    add("X4", "Owns home AND (checking rich or none)",
        lambda d: (d["Housing"] == "own") & d["Checking account"].isin(["rich", "none"]), -.20, "interaction")
    return R


class ExpertCF:
    """Forward-chaining over the KB: every rule whose condition holds 'fires', then a
    conflict-resolution strategy turns the fired CFs into a single score."""

    def __init__(self, strategy="mycin", drop_tags=(), tune_threshold=False):
        self.strategy, self.tune, self.thr = strategy, tune_threshold, 0.0
        self.rules = [r for r in build_rules() if r[4] not in drop_tags]

    def fired(self, d):
        return np.column_stack([r[2](d).values for r in self.rules]).astype(bool)

    def score(self, d):
        F = self.fired(d)
        cfs = np.array([r[3] for r in self.rules])
        M = F * cfs
        if self.strategy == "mycin":          # MYCIN: combine same-sign CFs, then merge pos/neg
            pos = 1 - np.prod(np.where(M > 0, 1 - M, 1), axis=1)
            neg = 1 - np.prod(np.where(M < 0, 1 + M, 1), axis=1)
            return (pos - neg) / (1 - np.minimum(pos, neg))
        if self.strategy == "vote":           # unweighted majority of fired rules
            return (F & (cfs > 0)).sum(1) - (F & (cfs < 0)).sum(1) + 0.0
        if self.strategy == "max":            # strongest single rule wins
            return M[np.arange(len(M)), np.abs(M).argmax(1)]
        raise ValueError

    def fit(self, d, yy):
        if self.tune:
            s = self.score(d)
            cand = np.unique(s)
            accs = [((s > t).astype(int) == yy).mean() for t in cand]
            self.thr = cand[int(np.argmax(accs))]
        return self

    def predict(self, d):
        s = self.score(d)
        return (s > self.thr).astype(int), s

    def size(self):
        return len(self.rules), 1.0

    def explain(self, row):
        d = row.to_frame().T.astype({"Age": int, "Credit amount": int, "Duration": int})
        return [(r[0], r[1], r[3]) for r in self.rules if bool(r[2](d).iloc[0])]


# ----------------------------------------------------------------------------- 2. fuzzy RBS
def trap(x, a, b, c, d):
    """trapezoid membership; use a==b for left shoulder, c==d for right shoulder."""
    x = np.asarray(x, float)
    up = np.where(b > a, (x - a) / max(b - a, 1e-9), (x >= b).astype(float))
    dn = np.where(d > c, (d - x) / max(d - c, 1e-9), (x <= c).astype(float))
    return np.clip(np.minimum(up, dn), 0, 1)


FUZZY_SETS = {
    "Duration": {"short": (0, 0, 12, 24), "medium": (12, 24, 24, 36), "long": (24, 42, 80, 80)},
    "Credit amount": {"low": (0, 0, 1500, 3000), "medium": (1500, 3500, 4500, 7000), "high": (4000, 8000, 20000, 20000)},
    "Age": {"young": (0, 0, 22, 30), "middle": (22, 32, 42, 52), "older": (40, 52, 90, 90)},
}


class FuzzyRBS:
    """Sugeno-type: firing strength = min (AND) of antecedent memberships (crisp categorical
    conditions have membership 0/1); output = weighted average of rule consequents
    (bad = 1, good = 0)."""

    def __init__(self, tune_threshold=False):
        self.tune, self.thr = tune_threshold, 0.5
        m = lambda v, s: (lambda d: trap(d[v], *FUZZY_SETS[v][s]))
        c = lambda col, vals: (lambda d: d[col].isin(vals).values.astype(float))
        one = lambda *fs: (lambda d: np.minimum.reduce([f(d) for f in fs]))
        self.rules = [
            ("F1", "IF checking little AND duration long THEN bad", one(c("Checking account", ["little"]), m("Duration", "long")), 1, 1.0),
            ("F2", "IF checking little AND amount high THEN bad", one(c("Checking account", ["little"]), m("Credit amount", "high")), 1, 1.0),
            ("F3", "IF duration long AND amount high THEN bad", one(m("Duration", "long"), m("Credit amount", "high")), 1, 1.0),
            ("F4", "IF checking little AND savings little THEN bad", one(c("Checking account", ["little"]), c("Saving accounts", ["little"])), 1, 0.8),
            ("F5", "IF age young AND duration medium/long THEN bad", one(m("Age", "young"), lambda d: np.maximum(m("Duration", "medium")(d), m("Duration", "long")(d))), 1, 0.7),
            ("F6", "IF housing rent/free AND checking little THEN bad", one(c("Housing", ["rent", "free"]), c("Checking account", ["little"])), 1, 0.6),
            ("F7", "IF duration long THEN bad", m("Duration", "long"), 1, 0.5),
            ("F8", "IF amount high THEN bad", m("Credit amount", "high"), 1, 0.4),
            ("F9", "IF no checking account THEN good", c("Checking account", ["none"]), 0, 1.0),
            ("F10", "IF checking rich THEN good", c("Checking account", ["rich"]), 0, 0.9),
            ("F11", "IF savings rich/quite rich THEN good", c("Saving accounts", ["rich", "quite rich"]), 0, 0.8),
            ("F12", "IF duration short AND amount low THEN good", one(m("Duration", "short"), m("Credit amount", "low")), 0, 1.0),
            ("F13", "IF housing own AND age older THEN good", one(c("Housing", ["own"]), m("Age", "older")), 0, 0.6),
            ("F14", "IF housing own AND duration short THEN good", one(c("Housing", ["own"]), m("Duration", "short")), 0, 0.6),
        ]

    def score(self, d):
        num = np.zeros(len(d)); den = np.zeros(len(d))
        for _, _, f, cons, w in self.rules:
            mu = w * f(d)
            num += mu * cons; den += mu
        return np.where(den > 0, num / np.maximum(den, 1e-9), 0.5)

    def fit(self, d, yy):
        if self.tune:
            s = self.score(d)
            cand = np.quantile(s, np.linspace(.05, .95, 91))
            self.thr = cand[int(np.argmax([((s > t).astype(int) == yy).mean() for t in cand]))]
        return self

    def predict(self, d):
        s = self.score(d)
        return (s > self.thr).astype(int), s

    def size(self):
        return len(self.rules), 2.0


# ----------------------------------------------------------------------------- 3. rule induction
class SeqCover:
    """CN2/RIPPER-style sequential covering. Learns an ordered list of rules for the BAD class
    using greedy specialisation scored by Laplace precision (p+1)/(n+2); default class = good."""

    def __init__(self, max_len=3, min_cov=12, min_prec=0.70, max_rules=25, n_thr=9):
        self.max_len, self.min_cov, self.min_prec, self.max_rules, self.n_thr = max_len, min_cov, min_prec, max_rules, n_thr
        self.rules = []

    def _conds(self, d):
        conds = []
        for c in CATS:
            for v in sorted(d[c].unique()):
                conds.append((c, "==", v))
        for c in NUMS:
            for t in np.unique(np.quantile(d[c], np.linspace(.1, .9, self.n_thr))):
                conds += [(c, "<=", t), (c, ">", t)]
        return conds

    @staticmethod
    def _mask(d, cond):
        c, op, v = cond
        return (d[c] == v).values if op == "==" else ((d[c] <= v).values if op == "<=" else (d[c] > v).values)

    def fit(self, d, yy):
        d = d.reset_index(drop=True)
        conds = self._conds(d)
        C = np.column_stack([self._mask(d, c) for c in conds]).astype(np.float32)
        remaining = np.ones(len(d), bool)
        self.rules = []
        while len(self.rules) < self.max_rules and (remaining & (yy == 1)).sum() >= self.min_cov:
            cov = remaining.copy(); chosen = []
            for _ in range(self.max_len):
                P = C.T @ (cov & (yy == 1)); T = C.T @ cov
                lap = (P + 1) / (T + 2)
                cur = ((cov & (yy == 1)).sum() + 1) / (cov.sum() + 2)
                ok = (T >= self.min_cov) & (T < cov.sum()) & (lap > cur)
                if not ok.any():
                    break
                j = int(np.argmax(np.where(ok, lap + 1e-6 * T, -1)))
                chosen.append(conds[j]); cov = cov & C[:, j].astype(bool)
            if not chosen:
                break
            p, n = (cov & (yy == 1)).sum(), cov.sum()
            if (p + 1) / (n + 2) < self.min_prec:
                break
            self.rules.append((chosen, (p + 1) / (n + 2), int(n)))
            remaining &= ~cov
        return self

    def fired_first(self, d):
        d = d.reset_index(drop=True)
        first = np.full(len(d), -1)
        for k, (conds, _, _) in enumerate(self.rules):
            m = np.logical_and.reduce([self._mask(d, c) for c in conds])
            first = np.where((first == -1) & m, k, first)
        return first

    def predict(self, d):
        f = self.fired_first(d)
        conf = np.array([r[1] for r in self.rules] + [0.0])
        return (f >= 0).astype(int), np.where(f >= 0, conf[f], 0.3)

    def size(self):
        return len(self.rules), float(np.mean([len(r[0]) for r in self.rules])) if self.rules else 0.0

    def __str__(self):
        out = []
        for k, (conds, conf, n) in enumerate(self.rules, 1):
            body = " AND ".join(f"{c} {o} {v:.0f}" if isinstance(v, (float, np.floating)) else f"{c} = {v}" for c, o, v in conds)
            out.append(f"R{k}: IF {body} THEN bad   [Laplace precision={conf:.2f}, covers {n}]")
        return "\n".join(out + ["DEFAULT: good"])


# ----------------------------------------------------------------------------- sklearn wrappers
class TreeRules:
    def __init__(self, depth=4, leaf=15):
        self.m = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=SEED)

    def fit(self, d, yy): self.m.fit(d, yy); return self
    def predict(self, d): p = self.m.predict_proba(d)[:, 1]; return (p > .5).astype(int), p
    def size(self): return self.m.get_n_leaves(), float(self.m.get_depth())


class Sk:
    def __init__(self, m): self.m = m
    def fit(self, d, yy): self.m.fit(d, yy); return self
    def predict(self, d): p = self.m.predict_proba(d)[:, 1]; return (p > .5).astype(int), p
    def size(self): return np.nan, np.nan


class DedupFit:
    """Wrapper: drop exact duplicate training profiles before fitting (undo oversampling).
    Class-balance is restored with a rebalancing weight only for learners that support it;
    for SeqCover the positive-class precision is simply estimated on unique profiles."""
    def __init__(self, inner): self.m = inner
    def fit(self, d, yy):
        keep = ~d.astype(str).agg("|".join, axis=1).duplicated().values
        self.m.fit(d[keep], yy[keep]); return self
    def predict(self, d): return self.m.predict(d)
    def size(self): return self.m.size()
    def __str__(self): return str(self.m)


class Majority:
    def fit(self, d, yy): self.c = int(yy.mean() > .5); return self
    def predict(self, d): return np.full(len(d), self.c), np.full(len(d), .5)
    def size(self): return 0, 0.0


# system name -> (factory, feature space)
SYSTEMS = {
    "Majority baseline": (lambda: Majority(), "raw"),
    "Expert-MYCIN": (lambda: ExpertCF("mycin"), "raw"),
    "Expert-Vote": (lambda: ExpertCF("vote"), "raw"),
    "Expert-MaxRule": (lambda: ExpertCF("max"), "raw"),
    "Expert-MYCIN (no missing rules)": (lambda: ExpertCF("mycin", drop_tags=("missing",)), "raw"),
    "Expert-MYCIN (no interactions)": (lambda: ExpertCF("mycin", drop_tags=("interaction",)), "raw"),
    "Expert-MYCIN (tuned thr.)": (lambda: ExpertCF("mycin", tune_threshold=True), "raw"),
    "Fuzzy RBS": (lambda: FuzzyRBS(), "raw"),
    "Fuzzy RBS (tuned thr.)": (lambda: FuzzyRBS(tune_threshold=True), "raw"),
    "Seq. covering (induced)": (lambda: SeqCover(), "raw"),
    "Seq. covering (dedup train)": (lambda: DedupFit(SeqCover(min_cov=8, min_prec=0.60)), "raw"),
    "Decision tree (d=4)": (lambda: TreeRules(), "dum"),
    "Logistic regression": (lambda: Sk(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=.5))), "dum"),
    "Random forest": (lambda: Sk(RandomForestClassifier(300, min_samples_leaf=3, random_state=SEED, n_jobs=-1)), "dum"),
}


def metrics(yt, yp, s):
    tp = ((yp == 1) & (yt == 1)).sum(); fp = ((yp == 1) & (yt == 0)).sum()
    fn = ((yp == 0) & (yt == 1)).sum(); tn = ((yp == 0) & (yt == 0)).sum()
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    try: auc = roc_auc_score(yt, s) if len(np.unique(s)) > 1 else .5
    except Exception: auc = np.nan
    cost = (5 * fn + 1 * fp) / len(yt)          # German-credit cost matrix: accepting a bad loan costs 5x
    return dict(acc=(tp + tn) / len(yt), prec=prec, rec=rec, f1=f1, auc=auc, cost=cost, fpr=fp / max(fp + tn, 1))


# groups: identical feature vectors (oversampled duplicates) share one group id
GROUPS = pd.factorize(X.astype(str).agg("|".join, axis=1))[0]
UNIQUE = ~X.duplicated().values            # first occurrence of each distinct applicant profile


def run_cv(systems, n_rep=10, k=5, grouped=True, subset=None):
    """Repeated stratified k-fold. grouped=True keeps duplicate profiles in the same fold
    (StratifiedGroupKFold); grouped=False is the naive protocol that leaks duplicates.
    subset: boolean mask to evaluate on a (e.g. de-duplicated) subset of the data."""
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    idx = np.arange(len(y)) if subset is None else np.where(subset)[0]
    Xr, Xs, ys, gs = X.iloc[idx].reset_index(drop=True), Xd.iloc[idx].reset_index(drop=True), y[idx], GROUPS[idx]
    rows, oof, f = [], {n: np.zeros((len(ys), 2)) for n in systems}, 0
    for r in range(n_rep):
        sp = (StratifiedGroupKFold(k, shuffle=True, random_state=SEED + r).split(Xr, ys, gs) if grouped
              else StratifiedKFold(k, shuffle=True, random_state=SEED + r).split(Xr, ys))
        for a, b in sp:
            for name, (mk, space) in systems.items():
                A = Xr if space == "raw" else Xs
                m = mk().fit(A.iloc[a], ys[a])
                yp, s = m.predict(A.iloc[b])
                nr, nl = m.size()
                rows.append(dict(system=name, fold=f, n_rules=nr, avg_len=nl, **metrics(ys[b], yp, s)))
                if r == 0: oof[name][b, 0], oof[name][b, 1] = yp, s
            f += 1
    return pd.DataFrame(rows), oof


def corrected_t(diff, n_test_over_train=0.25):
    """Nadeau & Bengio (2003) corrected resampled t-test on per-fold differences."""
    k = len(diff); v = np.var(diff, ddof=1)
    t = np.mean(diff) / np.sqrt((1 / k + n_test_over_train) * v) if v > 0 else np.inf
    return t, 2 * stats.t.sf(abs(t), k - 1)


if __name__ == "__main__":
    # ---------- EDA table used to justify expert rules
    eda = []
    for c in ["Checking account", "Saving accounts", "Housing", "Purpose", "Job"]:
        g = pd.DataFrame({"v": X[c], "bad": y}).groupby("v")["bad"].agg(["mean", "count"])
        for v, r in g.iterrows(): eda.append((c, v, int(r["count"]), round(r["mean"], 3)))
    for c, bins in [("Duration", [0, 12, 24, 36, 100]), ("Credit amount", [0, 1500, 3000, 5000, 7500, 1e6]), ("Age", [0, 25, 35, 45, 100])]:
        g = pd.DataFrame({"v": pd.cut(X[c], bins), "bad": y}).groupby("v", observed=True)["bad"].agg(["mean", "count"])
        for v, r in g.iterrows(): eda.append((c, str(v), int(r["count"]), round(r["mean"], 3)))
    pd.DataFrame(eda, columns=["feature", "value", "n", "bad_rate"]).to_csv(f"{OUT}/eda_bad_rates.csv", index=False)

    # ---------- main CV
    res, oof = run_cv(SYSTEMS, grouped=True)
    res.to_csv(f"{OUT}/cv_fold_results.csv", index=False)
    agg = res.groupby("system", sort=False).agg(
        acc=("acc", "mean"), acc_sd=("acc", "std"), prec=("prec", "mean"), rec=("rec", "mean"),
        f1=("f1", "mean"), auc=("auc", "mean"), cost=("cost", "mean"), fpr=("fpr", "mean"),
        n_rules=("n_rules", "mean"), avg_len=("avg_len", "mean")).round(3)
    agg.to_csv(f"{OUT}/cv_summary.csv"); print(agg.to_string())

    # ---------- leakage experiment: naive vs group-aware CV, and de-duplicated data
    leak_sys = {k_: SYSTEMS[k_] for k_ in ["Expert-MYCIN (tuned thr.)", "Fuzzy RBS (tuned thr.)", "Seq. covering (induced)",
                                           "Decision tree (d=4)", "Logistic regression", "Random forest"]}
    naive, _ = run_cv(leak_sys, grouped=False)
    dedup, _ = run_cv(leak_sys, grouped=True, subset=UNIQUE)
    lk = pd.DataFrame({"naive_CV_acc": naive.groupby("system", sort=False).acc.mean(),
                       "grouped_CV_acc": res[res.system.isin(leak_sys)].groupby("system", sort=False).acc.mean(),
                       "dedup_grouped_acc": dedup.groupby("system", sort=False).acc.mean(),
                       "dedup_grouped_auc": dedup.groupby("system", sort=False).auc.mean(),
                       "dedup_grouped_recall_bad": dedup.groupby("system", sort=False).rec.mean()}).round(3)
    lk["inflation_naive_minus_grouped"] = (lk.naive_CV_acc - lk.grouped_CV_acc).round(3)
    lk.to_csv(f"{OUT}/leakage_experiment.csv"); print(lk.to_string())
    print("unique profiles:", UNIQUE.sum(), " bad share after dedup:", round(y[UNIQUE].mean(), 3))

    # ---------- significance (corrected resampled t-test on accuracy)
    pairs = [("Expert-MYCIN", "Expert-Vote"), ("Expert-MYCIN", "Expert-MaxRule"),
             ("Expert-MYCIN", "Expert-MYCIN (no missing rules)"), ("Expert-MYCIN", "Expert-MYCIN (no interactions)"),
             ("Expert-MYCIN (tuned thr.)", "Expert-MYCIN"), ("Fuzzy RBS (tuned thr.)", "Fuzzy RBS"),
             ("Seq. covering (induced)", "Expert-MYCIN (tuned thr.)"), ("Seq. covering (induced)", "Decision tree (d=4)"),
             ("Random forest", "Seq. covering (induced)"), ("Random forest", "Expert-MYCIN (tuned thr.)"),
             ("Random forest", "Logistic regression"), ("Logistic regression", "Expert-MYCIN (tuned thr.)"),
             ("Fuzzy RBS (tuned thr.)", "Expert-MYCIN (tuned thr.)")]
    P = res.pivot(index="fold", columns="system", values="acc")
    sig = []
    for a, b in pairs:
        dlt = (P[a] - P[b]).values; t, p = corrected_t(dlt)
        sig.append(dict(A=a, B=b, mean_diff=round(dlt.mean(), 4), t=round(t, 2), p=round(p, 4)))
    pd.DataFrame(sig).to_csv(f"{OUT}/significance.csv", index=False); print(pd.DataFrame(sig).to_string())

    # ---------- sensitivity of induced rules
    sens = []
    for ml in [1, 2, 3, 4]:
        for mp in [0.60, 0.70, 0.80]:
            r, _ = run_cv({"s": (lambda ml=ml, mp=mp: SeqCover(max_len=ml, min_prec=mp), "raw")}, n_rep=3, grouped=True)
            sens.append(dict(max_len=ml, min_prec=mp, acc=r.acc.mean(), rec=r.rec.mean(), n_rules=r.n_rules.mean()))
    sens = pd.DataFrame(sens).round(3); sens.to_csv(f"{OUT}/seqcover_sensitivity.csv", index=False); print(sens.to_string())

    # ---------- fairness probe (sex was NOT a model input): out-of-fold, first repeat
    fair = []
    for name in ["Expert-MYCIN (tuned thr.)", "Fuzzy RBS (tuned thr.)", "Seq. covering (induced)", "Random forest"]:
        for g in ["female", "male"]:
            m = sex == g; yp = oof[name][m, 0]; yt = y[m]
            fair.append(dict(system=name, sex=g, n=int(m.sum()), actual_bad=round(yt.mean(), 3),
                             pred_bad=round(yp.mean(), 3), acc=round((yp == yt).mean(), 3),
                             fpr=round(((yp == 1) & (yt == 0)).sum() / max((yt == 0).sum(), 1), 3),
                             tpr=round(((yp == 1) & (yt == 1)).sum() / max((yt == 1).sum(), 1), 3)))
    pd.DataFrame(fair).to_csv(f"{OUT}/fairness_probe.csv", index=False); print(pd.DataFrame(fair).to_string())

    # ---------- final models on all labelled data; rules + unlabeled test predictions
    seq = SeqCover().fit(X, y)
    open(f"{OUT}/induced_rules.txt", "w").write(str(seq) + "\n")
    print(seq)
    from sklearn.tree import export_text
    tree = TreeRules().fit(Xd, y)
    open(f"{OUT}/tree_rules.txt", "w").write(export_text(tree.m, feature_names=list(Xd.columns)))
    exp = ExpertCF("mycin", tune_threshold=True).fit(X, y)
    fz = FuzzyRBS(tune_threshold=True).fit(X, y)
    ep, es = exp.predict(Xte); fp_, fs = fz.predict(Xte); sp, ss = seq.predict(Xte)
    pred = pd.DataFrame({"ID": te["ID"], "Expert_score": es.round(3), "Expert_pred": np.where(ep == 1, "bad", "good"),
                         "Fuzzy_score": fs.round(3), "Fuzzy_pred": np.where(fp_ == 1, "bad", "good"),
                         "Induced_pred": np.where(sp == 1, "bad", "good")})
    pred["Expert_rules_fired"] = [", ".join(r[0] for r in exp.explain(Xte.iloc[i])) for i in range(len(Xte))]
    pred.to_csv(f"{OUT}/test_predictions_with_explanations.csv", index=False)
    json.dump({"expert_threshold": float(exp.thr), "fuzzy_threshold": float(fz.thr),
               "test_pred_bad_rate": {"expert": float(ep.mean()), "fuzzy": float(fp_.mean()), "induced": float(sp.mean())}},
              open(f"{OUT}/final_models_info.json", "w"), indent=2)

    # ---------- figures
    show = ["Majority baseline", "Expert-Vote", "Expert-MaxRule", "Expert-MYCIN", "Expert-MYCIN (tuned thr.)", "Fuzzy RBS",
            "Fuzzy RBS (tuned thr.)", "Seq. covering (induced)", "Decision tree (d=4)", "Logistic regression", "Random forest"]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    a = agg.loc[show]; cols = ["#bbbbbb"] + ["#e08a3c"] * 4 + ["#4c9a6a"] * 2 + ["#3b6fb6"] + ["#7b5ea7"] + ["#444444"] * 2
    ax.barh(show[::-1], a.acc[::-1], xerr=a.acc_sd[::-1], color=cols[::-1], capsize=3)
    ax.set_xlim(.4, .85); ax.set_xlabel("Accuracy (mean ± SD over 50 folds)"); ax.grid(axis="x", alpha=.3)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_accuracy.png", dpi=200); plt.close()

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for n, ls in [("Expert-MYCIN", "-"), ("Fuzzy RBS", "-"), ("Logistic regression", "--"), ("Random forest", "--"), ("Decision tree (d=4)", ":")]:
        fpr, tpr, _ = roc_curve(y, oof[n][:, 1]); ax.plot(fpr, tpr, ls, label=f"{n} (AUC={roc_auc_score(y, oof[n][:, 1]):.2f})")
    ax.plot([0, 1], [0, 1], "k:", lw=.8); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.legend(fontsize=7); plt.tight_layout(); plt.savefig(f"{OUT}/fig_roc.png", dpi=200); plt.close()

    fig, axs = plt.subplots(1, 3, figsize=(10, 2.8))
    for ax, (v, rng) in zip(axs, [("Duration", (0, 72)), ("Credit amount", (0, 12000)), ("Age", (18, 75))]):
        xs = np.linspace(*rng, 400)
        for s_, p_ in FUZZY_SETS[v].items(): ax.plot(xs, trap(xs, *p_), label=s_)
        ax.set_title(v, fontsize=9); ax.legend(fontsize=7); ax.set_ylim(-.02, 1.05)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_membership.png", dpi=200); plt.close()

    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for mp, g in sens.groupby("min_prec"): ax.plot(g.n_rules, g.acc, "o-", label=f"min precision {mp}")
    ax.set_xlabel("Mean number of induced rules"); ax.set_ylabel("CV accuracy"); ax.legend(fontsize=7); ax.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_sensitivity.png", dpi=200); plt.close()
    print("done")
