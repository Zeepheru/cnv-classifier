import csv
from pathlib import Path
from typing import Iterable

import numpy as np

SUPPORTED_INPUTS = [".npy", ".csv"]
SUPPORTED_OUTPUTS = [".csv"]


class FileLoader:
    def __init__(self, verbose: bool = False) -> None:
        self.verbose = verbose

    def load_from_paths(self, paths: list[str]) -> np.ndarray:
        curr_arr = np.zeros((0, 2507))

        for pathstring in paths:
            curr_arr = np.vstack((curr_arr, self._load_from_path(pathstring)))

        return curr_arr

    def _load_from_path(self, pathstring: str) -> np.ndarray:
        p = Path(pathstring)
        if p.is_file():
            return self._load_from_file(p)

        # p is directory
        curr_arr = np.zeros((0, 2507))
        for child in p.iterdir():
            # TODO does not handle recursive loading!
            if child.is_dir():
                # ignore
                continue

            child_arr = self._load_from_file(child)
            if child_arr is None:
                continue

            curr_arr = np.vstack((curr_arr, child_arr))

        return curr_arr

    def _load_from_file(self, p: Path) -> np.ndarray:
        if p.suffix not in SUPPORTED_INPUTS:
            print(f"[WARN] {p} is not a supported file format.")
            return

        # valid
        if p.suffix == ".npy":
            arr = np.load(p).astype(float)
        elif p.suffix == ".csv":
            arr = np.genfromtxt(p, delimiter=",", missing_values=0.0, dtype=float)
        else:
            # should never get here
            assert (
                False
            ), f"Mismatch between supported input list and loaded file: {p.suffix}"

        # now check arr
        if arr.shape != (2507) and (len(arr.shape) == 2 and arr.shape[1] != 2507):
            print(f"[WARN] array in {p} does not have 2507 bins.")
            return
        if len(arr.shape) > 2:
            print(f"[WARN] array in {p} has too many dimensions.")
            return

        if arr.shape == (2507):
            return arr[np.newaxis, :]

        return arr


class FileSaver:
    def __init__(self, verbose: bool = False) -> None:
        self.verbose = verbose

    def save_to_file(self, path: str, results) -> None:
        # should be able to accept list of list or 2d numpy array (if just output indexes)

        p = Path(path)

        if p.is_dir():
            print(f"[ERR] Output file {p} is not a file.")
            return

        if p.exists():
            print(
                f"[WARN] Output file {p} currently exists. Would you like to overwrite this file? (y/n)"
            )
            ans = input()
            if ans.lower() != "y":
                return

        if p.suffix not in SUPPORTED_OUTPUTS:
            print(f"[ERR] Output file {p} is not a supported file format.")
            return

        # Pass valid checks
        if p.suffix == ".csv":
            self._write_to_csv(p, data=results)
        else:
            # should never get here
            assert (
                False
            ), f"Mismatch between supported output list and specified file: {p.suffix}"

    def _write_to_csv(self, p: Path, data) -> None:
        assert isinstance(data, Iterable)

        with open(p, "w", newline="") as f:
            writer = csv.writer(f, delimiter=",")

            for row in data:
                assert isinstance(row, Iterable)
                writer.writerow(row)
