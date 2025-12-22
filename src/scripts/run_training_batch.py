import os
import subprocess
import sys
from pathlib import Path

def _src_dir() -> Path:
    return Path(__file__).resolve().parents[1]


def run_modules(modules: list[str]) -> tuple[list[str], list[str]]:
    succeeded: list[str] = []
    failed: list[str] = []

    src_dir = _src_dir()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(src_dir) + (os.pathsep + env["PYTHONPATH"] if "PYTHONPATH" in env else "")

    for mod in modules:
        cmd = [sys.executable, "-m", mod]
        print(f"\n=== Running: {' '.join(cmd)} (cwd={src_dir}) ===", flush=True)
        try:
            subprocess.run(cmd, cwd=str(src_dir), env=env, check=True)
        except subprocess.CalledProcessError as e:
            print(f"=== Failed: {mod} (exit={e.returncode}) ===", flush=True)
            failed.append(mod)
            continue
        succeeded.append(mod)
        print(f"=== Succeeded: {mod} ===", flush=True)

    return succeeded, failed


def main() -> int:
    modules = [
        # "scripts.cartpole_PPO.train",
        # "scripts.cheetah_SAC.train",
        # "scripts.cheetah_PPO.train",
        "scripts.hopper_SAC.train",
        "scripts.hopper_PPO.train",
    ]

    succeeded, failed = run_modules(modules)

    print("\n=== Finished ===")
    print("Succeeded:")
    for m in succeeded:
        print(f"- {m}")
    print("Failed:")
    for m in failed:
        print(f"- {m}")

    return 0

if __name__ == "__main__":
    raise SystemExit(main())


