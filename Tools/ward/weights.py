"""Ward's probit linkage weights, fitted on all eligible cohorts in a year."""

import numpy as np
import pandas as pd
import patsy
from scipy.linalg import qr
import statsmodels.api as sm


FORMULA = ("proportion ~ C(black) * (C(age10) + C(region_now) + wc + farmer + "
           "skilled + unskilled + C(urban)) + C(mover) + immigrant")
FEATURES = ["black", "age10", "region_now", "wc", "farmer", "skilled", "unskilled", "urban", "mover", "immigrant"]


def weight_features(records, regions):
    f = records.copy()
    f["region_now"] = np.floor(f.statefip.map(regions.set_index("statefip").region) / 10)
    f["black"] = f.race.eq(2).astype(int)
    f["age10"] = np.floor(f.age / 10) * 10
    major = np.floor(f.occ1950 / 100)
    f["wc"] = major.isin([0, 2, 3, 4]).astype(int)
    f["farmer"] = major.eq(1).astype(int)
    f["skilled"] = major.isin([5, 6]).astype(int)
    f["unskilled"] = (major.isin([7, 8, 9]) & f.occ1950.le(970)).astype(int)
    # Despite its name, Ward's mover variable is state of residence == birthplace.
    f["mover"] = f.statefip.eq(f.bpl).astype(int)
    f["immigrant"] = f.bpl.ge(120).astype(int)
    return f


def fit_linkage_weights(linked, population, regions, year, *, seed=12345, reference_output=None,
                        fixed_reference=False):
    """Fit a single year/number-of-links model and return weights in input order.

    linked MUST contain all Ward-eligible cohorts for this adult Census year,
    not just the final cohort. Its index must be unique. population is the male
    full-count reference population. Exact duplicate covariate patterns are
    collapsed with frequency weights to preserve the probit likelihood.

    The 1940 random foreign-born subsample uses numpy's documented generator;
    it is not claimed to reproduce Stata's particular random-number stream.

    With fixed_reference, population is a reference sample saved by an earlier
    fit and is used as it is: the immigration rule and the 1940 draw are not
    applied again, so a changed linked sample is compared with the same people.
    """
    if not linked.index.is_unique:
        raise ValueError("Linked sample requires unique row identifiers.")
    if year in (1900, 1910, 1920, 1930) and "yrimmig" not in population and not fixed_reference:
        raise ValueError(f"YRIMMIG is required for Ward's {year} reference population.")
    if linked.empty:
        raise ValueError("Cannot fit weights without linked observations.")
    lo, hi = linked.age.min(), linked.age.max()
    if year not in (1900, 1910, 1920, 1930, 1940):
        raise ValueError("The focused application supports adult years 1900-1940 only.")
    if fixed_reference:
        # A changed age range would have selected a different reference population.
        if population.age.min() != lo or population.age.max() != hi or population.occ1950.gt(970).any():
            raise ValueError(f"The fixed {year} reference sample does not match the linked age range.")
        p = population.copy()
    else:
        p = population.loc[population.age.between(lo, hi) & population.occ1950.le(970)].copy()
        if year in (1900, 1910, 1920, 1930):
            arrival_age = p.age - (year - p.yrimmig)
            p = p.loc[p.bpl.lt(120) | arrival_age.le(14)].copy()
        else:
            combined_bpl = pd.concat([linked.bpl, p.bpl], ignore_index=True)
            native = int(combined_bpl.lt(120).sum())
            foreign = int(combined_bpl.ge(120).sum())
            probability = np.floor((0.0206 * native / ((1 - 0.0206) * foreign)) * 100 + 0.5) / 100 if foreign else 1
            rng = np.random.Generator(np.random.PCG64(seed))
            # Original code draws for linked rows too, although only population rows
            # can be dropped. Preserve that draw count within this individual call.
            draws = rng.random(len(linked) + len(p))[len(linked):]
            p = p.loc[p.bpl.lt(120) | (draws < probability)].copy()
    if reference_output is not None:
        from pathlib import Path
        target = Path(reference_output)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Retain the actual reference identities for later A/B/C comparisons,
        # so adding recovered families need not redraw the 1940 population.
        p[["histid", "source_row"]].to_parquet(target, index=False, compression="zstd")
    l = weight_features(linked, regions)
    p = weight_features(p, regions)
    l["link"] = 1
    p["link"] = 0
    combined = pd.concat([l[FEATURES + ["link"]], p[FEATURES + ["link"]]], ignore_index=True)
    fraction_linked = float(combined.link.mean())
    grouped = combined.groupby(FEATURES, dropna=False).link.agg(["sum", "size"]).reset_index()
    grouped["proportion"] = grouped["sum"] / grouped["size"]
    response, design = patsy.dmatrices(FORMULA, grouped, return_type="dataframe")
    # The four occupational groups exhaust the sample. Stata omits redundant
    # columns automatically; make that step explicit rather than fitting an
    # unidentified parameter vector through a generalized inverse. Preserve
    # the intercept and select a full-rank basis for the remaining span.
    predictors = design.drop(columns="Intercept")
    centered = predictors.to_numpy(dtype=float)
    centered = centered - centered.mean(axis=0)
    _, triangular, pivot = qr(centered, mode="economic", pivoting=True)
    diagonal = np.abs(np.diag(triangular))
    tolerance = np.finfo(float).eps * max(centered.shape) * (diagonal.max() if len(diagonal) else 1)
    rank = int((diagonal > tolerance).sum())
    keep = ["Intercept"] + predictors.columns[np.sort(pivot[:rank])].tolist()
    omitted = [name for name in design if name not in keep]
    fitted = sm.GLM(response.iloc[:, 0], design[keep], freq_weights=grouped.loc[design.index, "size"],
                    family=sm.families.Binomial(sm.families.links.Probit())).fit(maxiter=200, tol=1e-10)
    if not fitted.converged:
        raise RuntimeError("Linkage-weight probit did not converge.")
    # Ward's predict and gen commands use Stata's default float storage. Keep
    # those rounding boundaries even though expressions are evaluated in double.
    prediction_design = patsy.build_design_matrices([design.design_info], l, return_type="dataframe")[0]
    phat = pd.Series(np.nan, index=l.index, dtype="float64")
    phat.loc[prediction_design.index] = fitted.predict(prediction_design[keep]).astype("float32").astype("float64")
    weights = ((1 - phat) / phat).astype("float32").astype("float64")
    weights = (weights * fraction_linked / (1 - fraction_linked)).astype("float32")
    weights = weights.replace([np.inf, -np.inf], np.nan)
    weights.index = linked.index
    audit = {"year": year, "linked_rows": len(linked), "reference_rows": len(p),
             "covariate_groups": len(grouped), "link_fraction": fraction_linked,
             "converged": bool(fitted.converged), "rng": "PCG64", "seed": seed,
             "parameters": {k: float(v) for k, v in fitted.params.items()},
             "omitted_collinear_terms": omitted, "model_rank": len(keep),
             "missing_weights": int(weights.isna().sum())}
    if reference_output is not None:
        audit["reference_identity_file"] = str(reference_output)
    return weights, audit
