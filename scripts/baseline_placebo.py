"""Out-of-sample, nonoverlapping masked-window placebo diagnostics.

Run: python scripts/baseline_placebo.py
Uses saved training parameters (including every saved Bayesian draw), never refits.
"""
import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor

import bsts_model as B
import bsts_bayes as BB
import numpy as np
import pandas as pd
from scipy.stats import binomtest


def windows(y, since, after):
    # A fictitious one-day alert followed by the configured recovery period.
    length = after + 1
    good = (y.notna() & (since > after) & (y.index > B.TRAIN_END)).to_numpy()
    out, i = [], 0
    while i <= len(y) - length:
        if good[i:i + length].all():
            out.append((i, length))
            i += length
        else:
            i += 1
    return out


def saved_params(mod, station, after, model):
    if model == 'bayes':
        return BB.load_draws(station, after, mod).to_numpy()
    prefix = B.PREFIX[model]
    info = pd.read_csv(B.RESULTS / f'{prefix}_fitinfo.csv')
    row = info[(info.station == station) & (info.after == after)].iloc[0]
    coef = pd.read_csv(B.RESULTS / f'{prefix}_coef.csv')
    coef = coef[(coef.station == station) & (coef.after == after)].set_index('var').coef
    return np.array([[coef[n.removeprefix('beta.')] if n.removeprefix('beta.') in coef.index
                      else row[n] for n in mod.param_names]], dtype=float)


def forecast_block(result, start, length):
    """Propagate the predicted state without assimilating any placebo outcomes."""
    f = result.filter_results
    state = f.predicted_state[:, start].copy()
    predictions = []
    for t in range(start, start + length):
        z = f.design[:, :, 0 if f.design.shape[2] == 1 else t]
        intercept = f.obs_intercept[:, 0 if f.obs_intercept.shape[1] == 1 else t]
        predictions.append(float((z @ state + intercept)[0]))
        transition = f.transition[:, :, 0 if f.transition.shape[2] == 1 else t]
        c = f.state_intercept[:, 0 if f.state_intercept.shape[1] == 1 else t]
        state = transition @ state + c
    return np.asarray(predictions)


def run(job):
    station, after, model = job
    s = B.load(station)
    y, X, since, _ = B.make_xy(s, station, after)
    X = X.drop(columns=B.columns_to_drop(y, X))
    blocks = windows(y, since, after)
    mod = B.build(y, X, 'bsts' if model == 'bayes' else model)
    params = saved_params(mod, station, after, model)
    forecasts = [[] for _ in blocks]
    for param in params:
        result = mod.filter(param, cov_type='none')
        for values, (start, length) in zip(forecasts, blocks):
            values.append(forecast_block(result, start, length))
    rows = []
    for values, (start, length) in zip(forecasts, blocks):
        # Bayesian point prediction: posterior mean of conditional log means,
        # exponentiated; no simulated observation noise enters the diagnostic.
        pred = np.exp(np.mean(values, axis=0))
        actual = s.total.iloc[start:start + length].to_numpy()
        rows.append(dict(model=model, station=station, after=after,
                         start=y.index[start], end=y.index[start + length - 1], days=length,
                         actual_total=actual.sum(), baseline_total=pred.sum(),
                         effect_pct=(actual.sum() / pred.sum() - 1) * 100,
                         posterior_draws=len(params)))
    print(f'{model} {station} after={after}: {len(rows)} blocks', flush=True)
    return rows


def summarize(daily):
    rows = []
    for keys, d in daily.groupby(['model', 'station', 'after']):
        e = d.effect_pct.to_numpy()
        # Exact sign test of median bias; overlapping blocks are excluded.
        nonzero = e[e != 0]
        p = binomtest(int((nonzero > 0).sum()), len(nonzero), .5).pvalue if len(nonzero) else 1.
        rows.append(dict(zip(['model', 'station', 'after'], keys), n_blocks=len(e),
                         mean_effect_pct=e.mean(), median_effect_pct=np.median(e),
                         mean_abs_effect_pct=np.abs(e).mean(), min_effect_pct=e.min(),
                         max_effect_pct=e.max(), p_sign_two_sided=p))
    summary = pd.DataFrame(rows)
    # Benjamini-Hochberg over all station/model/window comparisons.
    p = summary.p_sign_two_sided.to_numpy()
    order = np.argsort(p)
    q = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    summary['q_bh'] = np.empty(len(p))
    summary.loc[order, 'q_bh'] = np.minimum(q, 1)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    jobs = list(itertools.product(B.C.STATIONS, B.AFTER_OPTIONS, ['bsts', 'bayes', 'sarimax']))
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run, jobs))
    detail = pd.DataFrame([r for group in rows for r in group])
    summary = summarize(detail)
    detail.to_csv(B.RESULTS / 'baseline_placebo_windows.csv', index=False, encoding='utf-8-sig')
    summary.to_csv(B.RESULTS / 'baseline_placebo_summary.csv', index=False, encoding='utf-8-sig')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
