"""Quick environment check for running SGLang on a Colab GPU VM."""

import platform
import subprocess
import sys


def run(cmd: str) -> str:
    try:
        return subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.STDOUT).strip()
    except subprocess.CalledProcessError as e:
        return f"<error: {e.output.strip()}>"


def main() -> None:
    print(f"Python: {sys.version.split()[0]} ({platform.platform()})")
    print("\n--- GPU ---")
    print(run("nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv"))

    print("\n--- Key packages ---")
    for pkg in ("torch", "transformers", "sglang", "openai"):
        try:
            mod = __import__(pkg)
            print(f"{pkg}: {getattr(mod, '__version__', 'installed')}")
        except ImportError:
            print(f"{pkg}: NOT INSTALLED")


if __name__ == "__main__":
    main()
