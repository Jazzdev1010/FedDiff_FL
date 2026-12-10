"""Weights & Biases preflight check.

A wandb project does not exist until something calls `wandb.init()` — there is no "create
project" step in the UI, and nothing appears in your account until a run has been logged.
This script sends one throwaway run, which creates the project and proves three things at
once: the package is installed, your login works, and the network can reach wandb.

Run it BEFORE a real experiment, so a twelve-hour job does not turn out to have been
logging nowhere.

    python scripts/wandb_check.py                    # uses configs/cifar10n_fedavg_baseline.yaml
    python scripts/wandb_check.py --mode offline     # test the no-internet path
    python scripts/wandb_check.py --project feddiff-test

The run is named `preflight-check` and tagged NON-SCIENTIFIC. Delete it from the UI
afterwards if you like — the project stays.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify wandb is usable, and create the project.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "cifar10n_fedavg_baseline.yaml",
        help="config to read entity/project/mode from",
    )
    parser.add_argument("--entity", default=None, help="override the config entity")
    parser.add_argument("--project", default=None, help="override the config project")
    parser.add_argument(
        "--mode",
        default=None,
        choices=["online", "offline", "disabled"],
        help="override the config mode. 'offline' writes locally for a later `wandb sync`.",
    )
    parser.add_argument(
        "--rounds", type=int, default=20, help="how many dummy points to log"
    )
    parser.add_argument(
        "--whoami",
        action="store_true",
        help="print your username, default entity and teams, then exit. "
             "Use this when runs are not appearing where you expect.",
    )
    return parser.parse_args(argv)


def whoami() -> int:
    """Report who wandb thinks you are, and which entity runs will default to.

    These are two different things, and confusing them is the usual reason a project does
    not appear. Signing up with an academic or work email makes wandb create an
    ORGANISATION entity (e.g. `alice-some-university`) and set it as your default, while
    your username stays `alice`. Runs then land under the organisation.
    """
    try:
        import wandb
    except ImportError:
        print("wandb is not installed here. `pip install wandb` first.", file=sys.stderr)
        return 2

    try:
        api = wandb.Api()
    except Exception as exc:  # noqa: BLE001
        print(f"could not reach the wandb API: {type(exc).__name__}: {exc}", file=sys.stderr)
        print("Are you logged in? Run `wandb login --relogin`.", file=sys.stderr)
        return 3

    username = default_entity = None
    teams: list[str] = []
    try:
        viewer = api.viewer
        username = getattr(viewer, "username", None) or getattr(viewer, "entity", None)
        teams = list(getattr(viewer, "teams", []) or [])
    except Exception:  # noqa: BLE001
        pass
    try:
        default_entity = api.default_entity
    except Exception:  # noqa: BLE001
        pass

    print(f"username        : {username or '(unknown)'}")
    print(f"default entity  : {default_entity or '(unknown)'}")
    print(f"teams / orgs    : {', '.join(teams) if teams else '(none listed)'}")

    candidates = [e for e in {default_entity, username, *teams} if e]
    print("\nEntities you can log to:")
    for entity in sorted(candidates):
        print(f"  https://wandb.ai/{entity}")

    print(
        "\nPut the one you want in configs/*.yaml as `logging.wandb_entity`, "
        "\nor leave it EMPTY to always use your default entity:"
        "\n\n  logging:"
        "\n    wandb_entity: \"\"        # use whatever wandb defaults to\n"
    )
    if default_entity and username and default_entity != username:
        print(
            f"NOTE: your default entity ({default_entity!r}) differs from your username "
            f"({username!r}).\nThat is normal for accounts created with an academic or work "
            f"email — wandb makes an\norganisation entity and defaults to it. Runs go to the "
            f"organisation, which is why\nnothing appears under your username."
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.whoami:
        return whoami()

    # --- read the defaults out of the real config so this checks what runs will use ---
    entity, project, mode = args.entity, args.project, args.mode
    if None in (entity, project, mode):
        sys.path.insert(0, str(REPO_ROOT))
        try:
            from feddiff.config import load_config

            cfg = load_config(args.config)
            entity = entity or cfg.logging.wandb_entity
            project = project or cfg.logging.wandb_project
            mode = mode or cfg.logging.wandb_mode
        except Exception as exc:  # noqa: BLE001
            print(f"could not read {args.config} ({exc}); falling back to defaults")
            entity = entity or "suchismitamaharana2000"
            project = project or "feddiff"
            mode = mode or "online"

    # An empty entity means "use whatever wandb defaults to", which is the robust choice
    # when an organisation entity exists. wandb.init(entity=None) does exactly that.
    print(f"entity : {entity or '(default - whatever wandb resolves to)'}")
    print(f"project: {project}")
    print(f"mode   : {mode}\n")

    try:
        import wandb
    except ImportError:
        print(
            "wandb is not installed in this environment.\n\n"
            "  On the server:  conda activate feddiff && pip install wandb\n"
            "  On the laptop:  pip install wandb        (optional - only to test your account)\n",
            file=sys.stderr,
        )
        return 2

    print(f"wandb {wandb.__version__}")

    try:
        run = wandb.init(
            entity=entity or None,
            project=project,
            name="preflight-check",
            job_type="preflight",
            tags=["NON-SCIENTIFIC", "preflight"],
            notes="Connectivity check from scripts/wandb_check.py. Safe to delete.",
            mode=mode,
            config={"purpose": "verify wandb is reachable and the project exists"},
            reinit=True,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"\nwandb.init failed: {type(exc).__name__}: {exc}\n", file=sys.stderr)
        print(
            "Most likely causes, in order:\n"
            f"  1. WRONG ENTITY         -> '{entity}' may not exist, or may not be yours.\n"
            "                             Run `python scripts/wandb_check.py --whoami`\n"
            "                             to see your username, default entity and teams.\n"
            "                             Accounts made with an academic email get an\n"
            "                             organisation entity like `you-your-university`.\n"
            "  2. Not logged in        -> `wandb login --relogin`, paste your API key\n"
            "  3. No outbound internet -> retry with --mode offline, `wandb sync` later\n",
            file=sys.stderr,
        )
        return 3

    # A couple of curves so the project has something to render.
    for step in range(args.rounds):
        run.log(
            {
                "preflight/accuracy": 1.0 - math.exp(-step / 5.0),
                "preflight/loss": math.exp(-step / 5.0) * 2.3,
            },
            step=step,
        )

    url = getattr(run, "url", None)
    actual_entity = getattr(run, "entity", None)
    run.finish()

    if actual_entity and entity and actual_entity != entity:
        print(
            f"\nNOTE: you asked for entity {entity!r} but the run landed under "
            f"{actual_entity!r}.\nUpdate logging.wandb_entity in configs/*.yaml to "
            f"{actual_entity!r}."
        )
    elif actual_entity and not entity:
        print(f"\nResolved default entity: {actual_entity!r}")

    print("\nOK - a run was logged.")
    if mode == "offline":
        print(
            "\nOffline mode: nothing was uploaded yet. Sync it with\n"
            "    wandb sync wandb/offline-run-*\n"
            "from a machine with internet access."
        )
    else:
        shown = actual_entity or entity
        print(f"\nProject should now be visible at:\n    https://wandb.ai/{shown}/{project}")
        if url:
            print(f"This run:\n    {url}")
        print("\nDelete the 'preflight-check' run from the UI if you like; the project stays.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
