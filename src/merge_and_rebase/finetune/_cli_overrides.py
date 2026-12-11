"""``--k`` / ``--lr`` / ``--out-dir``, shared by the vision and text entry points.

Kept in one place because the subtlety is the same on both sides and was a bug
on one of them: the config is deep-copied twice, once for the global view and
once per task, and every per-task value is read from the second copy. Applying
an override to a copy therefore does nothing visible -- the run completes at
the file's settings, in the file's directory, and reads as a successful
experiment of the wrong thing. Apply to the config both copies are taken from.
"""

from __future__ import annotations

from typing import Any


def add_sweep_arguments(group: Any) -> None:
    """Register the three flags on an argparse group."""

    group.add_argument(
        "--k",
        type=int,
        default=None,
        help="Override strategy.params.subspace.k.",
    )
    group.add_argument("--lr", type=float, default=None, help="Override common.train.lr.")
    group.add_argument("--out-dir", type=str, default=None, help="Override common.output.out_dir.")


def apply_sweep_overrides(common: dict[str, Any], args: Any) -> None:
    """Apply the three flags onto ``common``, in place, before it is copied.

    The three are independent: ``--k`` changes the rank and nothing else. The
    learning rate belongs with it -- AdamW displaces each coordinate by about
    the rate whatever the gradient scale, so a k x k core puts ||Delta|| at
    roughly lr * k -- but which rate a sweep should use is the caller's call,
    not this function's, so it is passed rather than derived.
    """

    applied: list[str] = []

    if getattr(args, "out_dir", None) is not None:
        common.setdefault("output", {})["out_dir"] = str(args.out_dir)
        applied.append(f"out_dir={args.out_dir}")

    if getattr(args, "lr", None) is not None:
        common.setdefault("train", {})["lr"] = float(args.lr)
        applied.append(f"lr={float(args.lr):g}")

    if getattr(args, "k", None) is not None:
        subspace = (
            common.setdefault("strategy", {})
            .setdefault("params", {})
            .setdefault("subspace", {})
        )
        k_cfg = int(subspace.get("k", 64))
        k_new = int(args.k)
        if k_new < 1:
            raise ValueError("--k must be positive")
        subspace["k"] = k_new
        applied.append(f"k={k_new}")
        if k_new != k_cfg and getattr(args, "out_dir", None) is None:
            # The basis cache keys on k, so bases never collide; checkpoints
            # key on nothing but the task, so they do. A sweep arm run without
            # --out-dir overwrites whatever is already in that directory.
            print(
                f"WARNING: --k {k_new} without --out-dir. Checkpoints will "
                f"overwrite the k={k_cfg} run in "
                f"{common.get('output', {}).get('out_dir', '?')}"
            )

    # Printed because a silently dropped override is the failure mode here.
    if applied:
        print("CLI overrides applied: " + ", ".join(applied))
