"""VS Code entry point. Run this file without arguments for the S14 demo."""
from pathlib import Path
import argparse
import importlib
import sys
import unittest

ROOT = Path(__file__).resolve().parent
COMMANDS = {
    "demo": "Run the S14 example and save the comparison image",
    "cloud": "Inspect available pairs or prepare voxel caches",
    "register": "Register complete TLS/ULS pairs",
    "view": "Save plots or open the interactive viewer",
    "evaluate": "Score saved predictions independently",
    "export": "Export only a complete set of 17 predictions",
    "test": "Run the local test suite",
}


def demo(argv):
    from forestreg import register, view
    from forestreg.cloud import DATA

    parser = argparse.ArgumentParser(prog="python main.py demo")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--show", action="store_true", help="Open interactive 3D viewer")
    args = parser.parse_args(argv)
    folder = ROOT / "runs" / "demo"
    common = ["--plots", "S14", "--data", str(args.data)]
    register.main([*common, "--out", str(folder)])
    view.main([*common, "--runs", str(folder)] + (["--show"] if args.show else []))
    print("S14 results:", folder / "S14.json", folder / "S14.png", sep="\n")


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(
        description="TLS to ULS registration. No arguments runs the S14 demo.",
        epilog="\n".join(f"  {k:10} {v}" for k, v in COMMANDS.items()),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("command", choices=COMMANDS, nargs="?", default="demo")
    command = parser.parse_args(args[:1]).command
    if command == "demo":
        demo(args[1:])
    elif command == "test":
        argparse.ArgumentParser(prog="python main.py test").parse_args(args[1:])
        suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
        if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
            return 1
    else:
        module = importlib.import_module(f"forestreg.{command}")
        module.main(args[1:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
