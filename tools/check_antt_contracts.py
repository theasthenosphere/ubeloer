#!/usr/bin/env python3
"""Check the AnTT model with fresh elaboration and both kernels."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "language_release" / "antt"


def run(args, env):
    return subprocess.run(args, env=env, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, check=False)


def require_success(args, env):
    result = run(args, env)
    if result.returncode:
        raise RuntimeError(result.stdout)
    return result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--antt", required=True, type=Path)
    parser.add_argument("--antt-core", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path,
                        help="Workspace scratch directory for temporary caches")
    args = parser.parse_args()
    antt, core = str(args.antt.resolve()), str(args.antt_core.resolve())
    with tempfile.TemporaryDirectory(prefix="antt-contracts-", dir=args.scratch) as tmp:
        tmp = Path(tmp)
        env = dict(os.environ, ANTT_CACHE_DIR=str(tmp / "cache"))
        fresh = require_success([antt, "check", "--no-cache", str(PROJECT)], env)
        if "0 with holes" not in fresh:
            raise RuntimeError("Fresh elaboration did not report zero holes")
        require_success([antt, "check", str(PROJECT)], env)
        output = require_success(
            [core, "--kernel", "both", "--allow-native-ext", "nat",
             "--show", "ubeloer_contracts.advance-bound", env["ANTT_CACHE_DIR"]], env)
        if not all(marker in output for marker in ("checked:", "kernel: new", "kernel: proved")):
            raise RuntimeError("Unexpected kernel report:\n" + output)
        bad = tmp / "negative"
        bad.mkdir()
        shutil.copy(PROJECT / "antt-project.json", bad)
        (bad / "Lib.antt").write_text(
            "from Prim.Native.Nat use ℕ, ◌+◌, ◌≤◌, ◌<◌\n"
            "false-bound : (i n : ℕ) → i < n → i + 2 ≤ n\n"
            "false-bound i n h = omega h\n", encoding="utf-8")
        result = run([antt, "check", "--no-cache", str(bad)], env)
        if result.returncode == 0 or "TacticRefused" not in result.stdout or "goal does not follow" not in result.stdout:
            raise RuntimeError("False theorem was not rejected as expected:\n" + result.stdout)
        print("Fresh AnTT elaboration and both kernels passed; false bound rejected.")


if __name__ == "__main__":
    main()
