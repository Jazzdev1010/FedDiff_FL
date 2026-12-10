"""Client-profiling signals.

Tiering follows plan.md §5 and the design rule in §4.5: **only server-verifiable signals may
decide a client's profile.**

  Tier 1  server-side, from submitted updates only    (transition shape, stationarity)
  Tier 2  server-side, with the clean root set        (probe accuracy)  <- implemented
  Tier 3  client-reported, corroborating only        (not implemented; spoofable)

Nothing in this package reads a client's true profile except `separation_report`, which is
explicitly a diagnostic and is never on a decision path.
"""

from feddiff.signals.probe import ProbeResult, compute_probe, separation_report

__all__ = ["ProbeResult", "compute_probe", "separation_report"]
