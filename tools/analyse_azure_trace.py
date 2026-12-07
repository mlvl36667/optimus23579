#!/usr/bin/env python3
"""Structure of the Azure LLM inference traces (2023: one hour, 2024: one week).

Usage: analyse_azure_trace.py TRACE.csv [TRACE.csv ...] > summary.txt

For every trace it reports what matters for the routing study:
  * size, time span, mean rate, and token lengths (context / generated);
  * rate over time at 1 s, 10 s, 60 s and 1 h resolution (quantiles), the
    daily pattern, and the peak-to-mean and peak-to-trough ratios;
  * burstiness: index of dispersion (variance / mean of counts per window;
    1 for a Poisson stream) at 1 s, 10 s and 60 s;
  * load changes on the GPU wake-up time scale: the ratio of the rate in the
    next W seconds to the rate in the previous W seconds (W = 5, 10, 30 s);
  * predictability: the error of a time-of-day forecast (same minute of the
    previous day) and of a persistence forecast (the last 10 s) for the rate
    10 s ahead.
Columns: TIMESTAMP, ContextTokens, GeneratedTokens.
"""
import sys

import numpy as np
import pandas as pd

Q = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999]


def quant(x):
    v = np.quantile(x, Q)
    return "  ".join(f"p{int(q * 1000) / 10:g}={a:.3g}" for q, a in zip(Q, v))


def counts(t, width):
    """Arrivals per window of `width` seconds (t in seconds from start)."""
    n = int(np.ceil(t[-1] / width)) + 1
    return np.bincount((t // width).astype(np.int64), minlength=n)[:-1].astype(float)


def analyse(path):
    df = pd.read_csv(path)
    ts = pd.to_datetime(df["TIMESTAMP"], utc=True, format="ISO8601")
    order = np.argsort(ts.values)
    ts, ctx, gen = ts.iloc[order], df["ContextTokens"].values[order], df["GeneratedTokens"].values[order]
    t = (ts - ts.iloc[0]).dt.total_seconds().values
    span = t[-1]
    print(f"=== {path}")
    print(f"requests {len(t):,}   from {ts.iloc[0]}  to {ts.iloc[-1]}   span {span / 3600:.2f} h")
    print(f"mean rate {len(t) / span:.2f} requests/s")
    print(f"context tokens    {quant(ctx)}   mean {ctx.mean():.0f}")
    print(f"generated tokens  {quant(gen)}   mean {gen.mean():.0f}")
    print(f"corr(log context, log generated) {np.corrcoef(np.log1p(ctx), np.log1p(gen))[0, 1]:+.2f}")
    print(f"generated tokens == 0: {np.mean(gen == 0) * 100:.1f}%   <= 16: {np.mean(gen <= 16) * 100:.1f}%")

    print("\nrate (requests/s) per window:")
    for w in (1, 10, 60, 3600):
        if span < 3 * w:
            continue
        c = counts(t, w) / w
        print(f"  {w:5d} s  {quant(c)}   max/mean {c.max() / c.mean():.2f}  "
              f"p99/p1 {np.quantile(c, 0.99) / max(np.quantile(c, 0.01), 1e-9):.1f}")

    print("\nindex of dispersion (var/mean of counts; Poisson = 1):")
    for w in (1, 10, 60):
        c = counts(t, w)
        print(f"  {w:3d} s  {c.var() / c.mean():.2f}")

    print("\nload change on the wake-up time scale: rate(next W s) / rate(previous W s)")
    c1 = counts(t, 1)
    for w in (5, 10, 30):
        s = np.convolve(c1, np.ones(w), "valid")  # arrivals in [i, i + w)
        prev, nxt = s[:-w], s[w:]
        ok = prev > 0
        r = nxt[ok] / prev[ok]
        print(f"  W={w:2d} s  {quant(r)}   share >1.5x {np.mean(r > 1.5) * 100:.2f}%  "
              f">2x {np.mean(r > 2) * 100:.2f}%  >4x {np.mean(r > 4) * 100:.3f}%")

    if span > 2 * 86400:
        print("\ndaily pattern (mean requests/s per hour of day, UTC):")
        hours = ts.dt.hour.values
        per_hour = np.bincount(hours, minlength=24) / (span / 86400 * 3600)
        print("  " + " ".join(f"{h:02d}:{v:.1f}" for h, v in enumerate(per_hour)))
        days = ts.dt.date.values
        per_day = pd.Series(1, index=days).groupby(level=0).sum()
        print("  per day: " + ", ".join(f"{d}: {n:,}" for d, n in per_day.items()))

        print("\npredictability of the rate 10 s ahead (mean over 10 s windows):")
        c10 = counts(t, 10) / 10
        day = 8640  # 10 s windows per day
        target = c10[day + 1:]
        tod = c10[1:-day]           # same window, previous day
        pers = c10[day:-1]          # previous window
        for name, f in (("time of day (previous day)", tod), ("persistence (last 10 s)", pers),
                        ("mean of both", (tod + pers) / 2)):
            ok = target > 0
            rel = np.abs(f[ok] - target[ok]) / target[ok]
            print(f"  {name:28s} median rel. error {np.median(rel) * 100:5.1f}%   "
                  f"p90 {np.quantile(rel, 0.9) * 100:5.1f}%")
    print()


if __name__ == "__main__":
    for p in sys.argv[1:]:
        analyse(p)
