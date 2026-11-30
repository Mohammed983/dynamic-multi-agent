"""Inspect a journaled execution offline, without credentials or provider clients."""
import argparse
import json
from pathlib import Path
from src.execution import inspect_execution


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect_execution(args.output), indent=2))


if __name__ == '__main__':
    main()
