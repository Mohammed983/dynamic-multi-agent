"""Export verified signed paired examples as a committed immutable bundle."""
import argparse
import json
from pathlib import Path
from src.paired_collection import export


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.prefix, args.output), indent=2))


if __name__ == '__main__':
    main()
