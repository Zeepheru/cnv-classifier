import numpy as np
import pandas as pd


def mask_n_max_values(arr: np.ndarray, n: int) -> np.ndarray:
    # Flatten the array to find the n largest values easily
    arr_flat = arr.flatten()
    sorted_arr = np.sort(arr_flat)
    nth_largest_val = sorted_arr[-n]

    mask_flat = arr_flat >= nth_largest_val

    # Reshape back to original shape
    return mask_flat.reshape(arr.shape)


def print_unique_counts(arr: np.ndarray) -> None:
    print(pd.Series(arr.flatten()).value_counts())
