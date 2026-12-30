"""Shared command-line helpers."""

from __future__ import annotations

import argparse

from .config import Config, load_config


def add_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default="configs/default.json", help="path to the JSON config")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY.PATH=VALUE",
        help="override a config value for this run (repeatable), e.g. farms.irrigation_to_moisture=400",
    )


def config_from_args(args: argparse.Namespace) -> Config:
    return load_config(args.config, args.override)


def guard_seeds(cfg: Config, seeds: list[int], allow_test: bool, allow_study2_test: bool = False) -> None:
    """Refuse held-out test seeds unless explicitly allowed (SPEC §11).

    Study 1's test range needs ``allow_test``; Study 2's fresh test range (``seeds.test_2``, only in
    configs/study2.json) needs ``allow_study2_test``. The Study 2 test range is also refused under any other
    configuration, because other configurations do not know it exists.
    """
    test_lo, test_hi = cfg.seeds.test
    touched = [s for s in seeds if test_lo <= s <= test_hi]
    if touched and not allow_test:
        raise SystemExit(
            f"refusing to use held-out test seeds {test_lo}-{test_hi} "
            f"({len(touched)} requested); pass --allow-test-seeds in Phase 5 only"
        )
    lo2, hi2 = cfg.seeds.test_2 if cfg.seeds.test_2 is not None else STUDY2_TEST_RANGE
    touched2 = [s for s in seeds if lo2 <= s <= hi2]
    if touched2 and not (allow_study2_test and cfg.seeds.test_2 is not None):
        raise SystemExit(
            f"refusing to use the Study 2 test seeds {lo2}-{hi2} ({len(touched2)} requested); they are used once, "
            "with configs/study2.json and --allow-study2-test-seeds, after the models are frozen"
        )
    lo3, hi3 = STUDY3_TEST_RANGE
    touched3 = [s for s in seeds if lo3 <= s <= hi3]
    if touched3:
        raise SystemExit(
            f"refusing to use the locked Study 3 test seeds {lo3}-{hi3} ({len(touched3)} requested); "
            "they are reserved for an approved Study 3 confirmation (docs/STUDY3_PROTOCOL.md) and no flag opens them here"
        )


# Fixed in docs/STUDY2_PROTOCOL.md; guarded even when a configuration does not define it.
STUDY2_TEST_RANGE = (60000, 60199)
# Reserved in docs/STUDY3_PROTOCOL.md (Gate B only); always refused by this guard.
STUDY3_TEST_RANGE = (61000, 61999)
