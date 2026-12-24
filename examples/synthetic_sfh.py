"""Two SYNTHETIC galaxies; the same as ``hostsfh demo --out DIR``. No real galaxy is fitted."""
import sys

from hostsfh.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["demo", *sys.argv[1:]]))
