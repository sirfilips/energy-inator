"""Cross-platform launcher for the Energyinator Streamlit GUI."""

from pathlib import Path
import subprocess
import sys


def main() -> int:
    """Locates app_gui.py and launches Streamlit with any forwarded CLI arguments."""
    pkg_root = Path(__file__).resolve().parent.parent
    candidates = [pkg_root / "app_gui.py", Path.cwd() / "app_gui.py"]

    app_path = next((p for p in candidates if p.is_file()), None)
    if app_path is None:
        print(
            "Error: Could not locate 'app_gui.py'. Run this command from the Energyinator repository root.",
            file=sys.stderr,
        )
        return 1

    cmd = [sys.executable, "-m", "streamlit", "run", str(app_path), *sys.argv[1:]]
    result = subprocess.run(cmd, check=False)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
