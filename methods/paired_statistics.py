"""Paired comparisons using stored scores. Binary slide source: 0 normal, 1 tumor.

Inputs represent two methods on the same observations at one sampling density.
Intervals are pointwise and conditional on the fitted models.
"""

import numpy as np

N = 10_000


def summarize(delta, draws):
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(delta), float(low), float(high)


def slide_means(planes):
    """For one method and metric, supply eligible rows with slide, cluster, score."""
    clusters = planes.groupby(["slide", "cluster"])["score"].mean()
    return clusters.groupby(level="slide").mean()


def image_contrast(paired):
    """One row per slide with columns slide, y, left, right. Scores are slide means."""
    table = paired.sort_values("slide")
    delta = (table.left - table.right).to_numpy()
    y = table.y.to_numpy()
    rng = np.random.default_rng(20261203)
    samples = []
    for label in np.unique(y):
        ix = np.flatnonzero(y == label)
        samples.append(rng.choice(ix, size=(N, len(ix)), replace=True))
    draws = delta[np.concatenate(samples, axis=1)].mean(1)
    return summarize(delta.mean(), draws)


def auroc_contrast(paired):
    """One out-of-fold row per cluster with fold, slide, y, left and right probabilities.

    Count tumor/normal cluster pairs ordered correctly, giving half credit for
    ties. Resampling a slide multiplies the contribution of all its clusters.
    """
    rng = np.random.default_rng(20261021)
    estimates = []
    draws = []
    for _, frame in paired.groupby("fold", sort=True):
        groups = []
        for label in (1, 0):
            side = frame[frame.y == label]
            names, index, counts = np.unique(
                side.slide.to_numpy(), return_inverse=True, return_counts=True
            )
            n = len(names)
            weights = rng.multinomial(n, [1 / n] * n, size=N)
            groups.append((side, index, counts, weights))
        (pos, pi, pn, pw), (neg, ni, nn, nw) = groups
        table = np.zeros((len(pn), len(nn)))
        for col, sign in (("left", 1), ("right", -1)):
            a = pos[col].to_numpy()[:, None]
            b = neg[col].to_numpy()[None, :]
            credit = (a > b) + 0.5 * (a == b)
            np.add.at(table, (pi[:, None], ni[None, :]), sign * credit)
        estimates.append(table.sum() / (pn.sum() * nn.sum()))
        totals = np.einsum("bi,ij,bj->b", pw, table, nw)
        draws.append(totals / ((pw @ pn) * (nw @ nn)))
    return summarize(np.mean(estimates), np.mean(draws, axis=0))
