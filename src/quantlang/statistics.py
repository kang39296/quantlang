import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.sandwich_covariance import cov_cluster


def bootstrap_mean(values, reps=2000, seed=42):
    """Rows must be independent question clusters, columns paired conditions/languages."""
    a = np.asarray(values, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    if not len(a) or not np.isfinite(a).all():
        raise ValueError("Bootstrap requires finite complete question clusters")
    rng = np.random.default_rng(seed)
    means = np.empty((reps, a.shape[1]))
    for start in range(0, reps, 100):
        idx = rng.integers(0, len(a), (min(100, reps-start), len(a)))
        means[start:start+len(idx)] = a[idx].mean(axis=1)
    return a.mean(axis=0), np.quantile(means, [.025, .975], axis=0), means


def cluster_summary(frame, column, reps=2000):
    by_id = frame.groupby("sample_id", sort=True)[column].mean()
    mean, ci, _ = bootstrap_mean(by_id.to_numpy(), reps)
    return {"estimate": float(mean[0]), "ci_low": float(ci[0, 0]), "ci_high": float(ci[1, 0]),
            "N_ids": len(by_id), "N_rows": len(frame)}


def ratio_ci(numerator, denominator, reps=2000, seed=42):
    a, b = np.asarray(numerator, dtype=float), np.asarray(denominator, dtype=float)
    if b.sum() == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    ratios = []
    for _ in range(reps):
        idx = rng.integers(0, len(a), len(a))
        if b[idx].sum() > 0:
            ratios.append(a[idx].sum()/b[idx].sum())
    low, high = np.quantile(ratios, [.025, .975])
    return float(a.sum()/b.sum()), float(low), float(high)


def fixed_effects(frame, outcomes=("jsd", "D", "centered_drift")):
    """Within-question FE with language indicators; question-clustered t inference.

    Small sample correction counts absorbed question intercepts, unlike naive OLS
    on demeaned data. t reference has G-1 df. No held-out FE predictions.
    """
    data = frame.copy().sort_values(["sample_id", "language"])
    if data.duplicated(["sample_id", "language"]).any():
        raise ValueError("Regression requires one original pair per ID/language")
    langs = sorted(set(data.language)-{"en"})
    X = pd.DataFrame({"lang_"+l: data.language.eq(l).astype(float) for l in langs}, index=data.index)
    X["log_tokens"] = np.log(data.input_tokens.astype(float))
    X["margin"] = data.margin.astype(float)
    groups = data.sample_id
    Xw = X - X.groupby(groups).transform("mean")
    records, fits = [], []
    for label, extra in [("A", []), ("B", ["log_tokens"]), ("C", ["margin"]), ("D", ["log_tokens", "margin"])]:
        columns = ["lang_"+l for l in langs] + extra
        x = Xw[columns].to_numpy(dtype=float)
        rank = np.linalg.matrix_rank(x)
        if rank != len(columns):
            raise ValueError(f"Unidentified FE design {label}: rank {rank}")
        G, N, K = groups.nunique(), len(data), len(columns)
        correction = G/(G-1) * (N-1)/(N-G-K)
        std = x.std(axis=0)
        cond = np.linalg.cond(x/std)
        for outcome in outcomes:
            y = data[outcome] - data.groupby("sample_id")[outcome].transform("mean")
            fit = sm.OLS(y.to_numpy(dtype=float), x).fit()
            covariance = cov_cluster(fit, groups.to_numpy(), use_correction=False)*correction
            se = np.sqrt(np.diag(covariance))
            tcrit = stats.t.ppf(.975, G-1)
            for j, term in enumerate(columns):
                beta = float(fit.params[j])
                stderr = float(se[j])
                p = float(2*stats.t.sf(abs(beta/stderr), G-1)) if stderr else 1.
                multiplier = np.log(2) if term == "log_tokens" else 1.
                records.append({"outcome": outcome, "specification": label, "term": term,
                                "coefficient": beta, "se_cluster": stderr,
                                "ci_low": beta-tcrit*stderr, "ci_high": beta+tcrit*stderr,
                                "p_raw": p, "effect_per_doubling": beta*multiplier if term == "log_tokens" else np.nan,
                                "doubling_ci_low": (beta-tcrit*stderr)*multiplier if term == "log_tokens" else np.nan,
                                "doubling_ci_high": (beta+tcrit*stderr)*multiplier if term == "log_tokens" else np.nan,
                                "N_rows": N, "N_ids": G, "cluster_df": G-1,
                                "within_R2": fit.rsquared, "standardized_condition_number": cond})
            fits.append({"outcome": outcome, "specification": label, "within_R2": fit.rsquared,
                         "N_rows": N, "N_ids": G, "rank": rank, "condition_number": cond})
    return pd.DataFrame(records), pd.DataFrame(fits)


def holm(frame, family_col="family"):
    frame = frame.copy()
    frame["p_holm"] = np.nan
    for _, part in frame.groupby(family_col):
        good = part.p_raw.notna()
        if good.any():
            frame.loc[part.index[good], "p_holm"] = multipletests(part.loc[good, "p_raw"], method="holm")[1]
    return frame


def paired_bootstrap_p(values, reps=2000, seed=42):
    """Two-sided centered cluster bootstrap test for a mean contrast."""
    values = np.asarray(values, dtype=float)
    _, _, samples = bootstrap_mean(values-values.mean(), reps, seed)
    return float((1+(np.abs(samples[:, 0]) >= abs(values.mean())).sum())/(reps+1))


def paired_fe_slope_bootstrap(frames, outcome="jsd", reps=2000, seed=42):
    """Matched-ID FE-D slope CIs across models, sharing each ID resample.

    Per-ID Gram matrices are sufficient for the within-ID regression; duplicate
    sampled IDs replicate whole language blocks, not independent rows.
    """
    ids=sorted(set.intersection(*(set(f.sample_id) for f in frames)))
    grams, vectors, points=[],[],[]
    for frame in frames:
        f=frame[frame.sample_id.isin(ids)].sort_values(["sample_id","language"]).copy()
        languages=sorted(set(f.language))
        if f.duplicated(["sample_id","language"]).any() or len(f)!=len(ids)*len(languages):
            raise ValueError("Matched slope bootstrap requires complete language blocks")
        x=pd.DataFrame({"lang_"+l:f.language.eq(l).astype(float) for l in languages if l!="en"},index=f.index)
        x["log_tokens"]=np.log(f.input_tokens.astype(float))
        x["margin"]=f.margin.astype(float)
        x=x-x.groupby(f.sample_id).transform("mean")
        y=f[outcome]-f.groupby("sample_id")[outcome].transform("mean")
        k=x.shape[1]
        xa=x.to_numpy(dtype=float).reshape(len(ids),len(languages),k)
        ya=y.to_numpy(dtype=float).reshape(len(ids),len(languages))
        gram=np.einsum("glk,glm->gkm",xa,xa)
        vec=np.einsum("glk,gl->gk",xa,ya)
        grams.append(gram); vectors.append(vec)
        points.append(np.linalg.solve(gram.sum(0),vec.sum(0))[-2]*np.log(2))
    rng=np.random.default_rng(seed)
    samples=np.empty((reps,len(frames)))
    for b in range(reps):
        counts=np.bincount(rng.integers(0,len(ids),len(ids)),minlength=len(ids))
        for j,(gram,vec) in enumerate(zip(grams,vectors)):
            samples[b,j]=np.linalg.solve(np.einsum("g,gkm->km",counts,gram),np.einsum("g,gk->k",counts,vec))[-2]*np.log(2)
    return np.asarray(points),np.quantile(samples,[.025,.975],axis=0),samples,len(ids)
