import argparse

from src.classifier_handler import ClassifierHandler


def main():
    parser = argparse.ArgumentParser(
        prog="python -m classifier",
        usage="%(prog)s [input-paths] [output-options] [options]",
    )
    parser.add_argument(
        "input_paths",
        nargs="*",
        help="any number of filepaths or directories containing files to be read",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("-o", "--output")

    args = parser.parse_args()

    classifier_handler = ClassifierHandler(
        paths=args.input_paths, verbose=args.verbose, output_file=args.output
    )
    classifier_handler.predict()
