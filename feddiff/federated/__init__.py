"""Flower integration: client, strategies, robust aggregation rules, simulation driver.

Deliberately empty of imports.

`robust.py` is pure NumPy so its tests run on the laptop, which has no torch (WORKFLOW.md).
Re-exporting anything here would drag `params.py` — and therefore torch — into every
import of the package, which defeats that entirely. Import from the submodules directly:

    from feddiff.federated.robust import multikrum_weights   # numpy only
    from feddiff.federated.params import get_weights         # needs torch
"""
