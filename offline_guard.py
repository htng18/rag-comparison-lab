"""Run release checks with network connections and child programs denied."""

import argparse
import runpy
import sys
from pathlib import Path


def deny_external_io(event, _args):
    # Asyncio uses a local socket pair to wake its event loop. Only outbound socket
    # operations are blocked so the unchanged async adapters can run their fixtures.
    """Reject network lookups, connections, and subprocess launches attempted by the selected check."""
    if event in {
        "socket.bind",
        "socket.connect",
        "socket.getaddrinfo",
        "socket.gethostbyaddr",
        "socket.gethostbyname",
        "socket.sendto",
        "subprocess.Popen",
        "os.system",
        "os.posix_spawn",
    }:
        raise AssertionError(f"Offline release check denied {event}")


def main():
    """Run one aggregate, demonstration or test check under an offline audit hook."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=("aggregate", "demo", "test"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    sys.addaudithook(deny_external_io)
    sys.path[:0] = [str(root), str(root / "src")]
    if args.check == "test":
        import pytest

        return pytest.main(["-q", "-p", "no:cacheprovider", "tests"])
    path = root / ("publication_data.py" if args.check == "aggregate" else "demo.py")
    sys.argv = [str(path), "verify"] if args.check == "aggregate" else [str(path)]
    runpy.run_path(str(path), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
