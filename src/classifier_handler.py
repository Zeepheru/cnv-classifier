import pickle

import numpy as np

from src.io import FileLoader, FileSaver
from src.utils.colors import format_text

NAMES_SHORT = [
    "Bladder",
    "Breast",
    "Cervical",
    "Colorectal",
    "UNUSED",
    "Liver",
    "Lung (A)",
    "Pancreatic",
    "Prostate",
    "Stomach and Esophageal",
]


class ClassifierHandler:
    def __init__(
        self, paths: list[str], verbose: bool = False, output_file: str = None
    ):
        self.verbose = verbose
        self.output_file = output_file

        self.file_loader = FileLoader()
        self.file_saver = FileSaver()

        self.X = self.file_loader.load_from_paths(paths)

        print(f"[INFO] Valid input samples found: {self.X.shape[0]}")

    def sample_printout(self, idx: int, sample_pred_indexes: np.ndarray):
        # only 1 sample
        output_lines = [
            format_text(f"Sample {idx}", bold=True),
            f"1. {NAMES_SHORT[sample_pred_indexes[0]]}",
            f"2. {NAMES_SHORT[sample_pred_indexes[1]]}",
            f"3. {NAMES_SHORT[sample_pred_indexes[2]]}",
            "",
        ]

        output_text = "\n".join(output_lines)
        print(output_text)

    def convert_prediction_vals_to_indexes(
        self, prediction_vals: np.ndarray
    ) -> np.ndarray:
        # horrid iterative method
        arr = np.zeros((prediction_vals.shape[0], prediction_vals.shape[1] - 1))
        arr = arr.astype(int)

        for i, row in enumerate(prediction_vals):
            top_sorted = list(np.argsort(row)[::-1])
            # print(top_sorted)
            top_sorted.remove(4)

            arr[i] = top_sorted

        return arr

    def predict(self):
        # Classify
        with open("src/models/heir_clf.pkl", "rb") as f:
            self.clf = pickle.load(f)

        if self.verbose:
            print("[DEBUG] Model loaded.")

        # print(self.clf.classes_)

        prediction_vals = self.clf.decision_function(self.X)

        if prediction_vals.shape == (2507):
            prediction_vals = prediction_vals[np.newaxis, :]

        # convert
        pred_indexes = self.convert_prediction_vals_to_indexes(prediction_vals)

        for i in range(pred_indexes.shape[0]):
            self.sample_printout(i, pred_indexes[i])

            if i == 6:
                print("Printouts disabled beyond 5 samples.")
                break

        # save to file
        if self.output_file:
            print(f"[INFO] Saving results to {self.output_file}.")

            # only top 3
            self.file_saver.save_to_file(
                path=self.output_file, results=pred_indexes[:, :3]
            )
