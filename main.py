"""Compatibility shim. The entry point is `python -m feddiff`.

This file used to be the entry point and was a complete one — it loaded a config, built
the federation, and called `flower_app.run`. Its docstring claimed otherwise ("Step 1 of
8 … it does not train anything yet"), which was stale by several steps.

`feddiff/cli.py` was then written as a second entry point, in the mistaken belief that the
project had none. Two entry points is one too many, and they had already drifted: this one
wrote the client registry as `client_registry.json` (which FedDiff's scorer and
`scripts/analyse_run.py` both read), the other wrote `registry.json` (which nothing reads).
Runs launched through the newer path silently lost the headline P2 false-exclusion metric.

`feddiff/cli.py` won because it has `--set`, `--dry-run`, `--no-download` and distinct exit
codes. Everything this file did that the other did not — the registry filename, the
`--no-deterministic` flag, the dump projection — moved across. This shim stays so that
`python main.py --config …` keeps working, and translates the two flags whose spelling
changed.
"""

from __future__ import annotations

import sys


DEPRECATION = (
    "main.py is deprecated. Use:  python -m feddiff --config <file>\n"
    "Forwarding this invocation."
)


def translate(argv: list[str]) -> list[str]:
    """Map the old flags onto the current ones.

    `--seed N` became `--set seed=N`; everything else kept its spelling.
    """
    out: list[str] = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--seed" and i + 1 < len(argv):
            out += ["--set", f"seed={argv[i + 1]}"]
            i += 2
        elif arg.startswith("--seed="):
            out += ["--set", f"seed={arg.split('=', 1)[1]}"]
            i += 1
        else:
            out.append(arg)
            i += 1
    return out


def main(argv: list[str] | None = None) -> int:
    from feddiff.cli import main as cli_main

    argv = list(sys.argv[1:] if argv is None else argv)
    print(DEPRECATION, file=sys.stderr)
    return cli_main(translate(argv))


if __name__ == "__main__":
    raise SystemExit(main())
