"""Read-only paired execution inspection, without provider initialization."""
import argparse
import json
from pathlib import Path
from src.paired_collection import inspect, inspect_archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix', type=Path)
    parser.add_argument('--archived', action='store_true', help='Structural evidence only; no current evaluator claim.')
    args = parser.parse_args()
    print(json.dumps((inspect_archive if args.archived else inspect)(args.prefix), indent=2))


if __name__ == '__main__':
    main()
