"""Ward's weighted OLS, IV, and age adjustments, with explicit conventions."""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class Estimate:
    method: str
    coefficient: float
    standard_error: float
    ci_lower: float
    ci_upper: float
    observations: int
    clusters: int
    first_stage_f: float | None = None

    def to_dict(self):
        return asdict(self)


def _complete(y, x, w, clusters, z=None):
    frame = pd.DataFrame({"y": y, "x": x, "w": w, "cluster": clusters})
    if z is not None:
        frame["z"] = z
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    frame = frame.loc[frame.w > 0]
    if len(frame) < 4 or frame.cluster.nunique() < 2:
        raise ValueError("Estimation requires at least four observations and two clusters.")
    return frame


def _cluster_meat(scores, clusters):
    codes, labels = pd.factorize(clusters, sort=False)
    sums = np.zeros((len(labels), scores.shape[1]))
    np.add.at(sums, codes, scores)
    return sums.T @ sums, len(labels)


def weighted_regression(y, x, weights, clusters, instrument=None):
    """Fit an intercept and one regressor using Stata's analytic-weight design.

    OLS uses regress's cluster finite-sample correction and t(G-1) intervals.
    IV is just-identified 2SLS; its covariance/interval convention is checked
    against ivregress on the synthetic Stata fixture, not inferred from defaults
    in a Python regression library.
    """
    f = _complete(y, x, weights, clusters, instrument)
    n = len(f)
    w = f.w.to_numpy(dtype=float, copy=True)
    w /= w.mean()
    yy = f.y.to_numpy(dtype=float)
    xx = np.column_stack([np.ones(n), f.x.to_numpy(dtype=float)])
    zz = xx if instrument is None else np.column_stack([np.ones(n), f.z.to_numpy(dtype=float)])
    if np.linalg.matrix_rank(xx) != 2 or np.linalg.matrix_rank(zz) != 2:
        raise ValueError("Regressor or instrument has no independent variation.")
    bread = np.linalg.inv((zz.T * w) @ xx)
    beta = bread @ ((zz.T * w) @ yy)
    residual = yy - xx @ beta
    meat, g = _cluster_meat(zz * (w * residual)[:, None], f.cluster)
    covariance = bread @ meat @ bread.T
    # Stata regress applies the cluster degrees-of-freedom adjustment. The
    # ivregress default is large-sample inference unless its small option is set.
    if instrument is None:
        covariance *= (g / (g - 1)) * ((n - 1) / (n - xx.shape[1]))
        critical = stats.t.ppf(0.975, g - 1)
    else:
        critical = stats.norm.ppf(0.975)
    se = float(np.sqrt(covariance[1, 1]))
    first_stage = None
    if instrument is not None:
        stage = weighted_regression(f.x, f.z, f.w, f.cluster)
        first_stage = (stage.coefficient / stage.standard_error) ** 2
    return Estimate(
        method="OLS" if instrument is None else "IV",
        coefficient=float(beta[1]), standard_error=se,
        ci_lower=float(beta[1] - critical * se),
        ci_upper=float(beta[1] + critical * se),
        observations=n, clusters=g, first_stage_f=first_stage,
    )


def age_residuals(frame, outcome, weight):
    """Residualize using Ward's cohort-specific son AND father age quartics.

    Residuals are predicted for every record with observed age controls, even
    outside the regression estimation sample, matching Stata predict, residuals.
    Each cohort is independent because Ward fully interacts all age terms with
    the cohort indicators. Working within one cohort therefore preserves this
    adjustment while avoiding the unrelated cohorts in the final regressions.
    """
    output = pd.Series(np.nan, index=frame.index, dtype=float)
    for _, part in frame.groupby("cohort_son1", dropna=True):
        controls = [np.ones(len(part))]
        for role in ("son1", "pop1"):
            age = part[f"age_{role}"].to_numpy(dtype=float) - 40
            controls.extend(age ** degree for degree in range(1, 5))
        design = np.column_stack(controls)
        y = part[outcome].to_numpy(dtype=float)
        w = part[weight].to_numpy(dtype=float)
        valid_x = np.isfinite(design).all(axis=1)
        fit = valid_x & np.isfinite(y) & np.isfinite(w) & (w > 0)
        if fit.sum() <= 9:
            raise ValueError("Too few observations to estimate the age adjustment.")
        root_w = np.sqrt(w[fit])
        # Column rescaling improves conditioning; it leaves the projection intact.
        scale = np.maximum(np.linalg.norm(design[fit], axis=0), 1)
        scaled = design / scale
        beta = np.linalg.lstsq(scaled[fit] * root_w[:, None], y[fit] * root_w, rcond=None)[0]
        predict = valid_x & np.isfinite(y)
        output.loc[part.index[predict]] = y[predict] - scaled[predict] @ beta
    return output


def estimate_cohort(frame, cohort=1900):
    """Figure 7's pooled Black-white adjusted-Song OLS and IV specification."""
    f = frame.loc[(frame.cohort_son1 == cohort) & frame.weight2.notna()].copy()
    ols = weighted_regression(f.rlit_song_adj_r, f.frlit_song_adj_r, f.weight2, f.serial_pop1)
    iv = weighted_regression(f.rlit_song_adj_r, f.frlit_song_adj_r, f.weight2, f.serial_pop1,
                             instrument=f.frlit_song_adj2_r)
    return {"cohort": cohort, "OLS": ols.to_dict(), "IV": iv.to_dict()}
