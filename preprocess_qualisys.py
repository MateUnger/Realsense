"""Qualisys preprocessing, taken from the "Qualisys preprocessing" cell in test.ipynb.

<name>_qualisys_raw.npz (converted from <name>_qualisys.c3d, in m)
    -> add mid_shoulder / mid_hip / center_of_mass
    -> median + Butterworth filter at 100 Hz -> <name>_qualisys.npz

Recordings are given as <participant>/<name>, relative to DATA_FOLDER.

Usage (from the repo root):
    realsense_env\\Scripts\\python.exe preprocess_qualisys.py p5_mate/<name>
    realsense_env\\Scripts\\python.exe preprocess_qualisys.py p5_mate/<name1> p5_mate/<name2>
"""

import os
import argparse
import numpy as np
from Util.util import load_keypoints_and_labels, add_mid_keypoints, filter_keypoints_median_butter

DATA_FOLDER = r"D:\munger\realsense_validation_moved"


def preprocess_qualisys(recording_path: str):
    recording_folder = os.path.normpath(os.path.join(DATA_FOLDER, recording_path))
    recording_name = os.path.basename(recording_folder)
    filename_qualisys_raw = os.path.join(recording_folder, recording_name + "_qualisys_raw.npz")
    out_filename_qualisys_keypoints = os.path.join(
        recording_folder, recording_name + "_qualisys.npz"
    )
    if not os.path.exists(filename_qualisys_raw):
        raise FileNotFoundError(f"File {filename_qualisys_raw} does not exist")

    qualisys_keypoints, qualisys_labels = load_keypoints_and_labels(filename=filename_qualisys_raw)
    qualisys_keypoints, qualisys_labels = add_mid_keypoints(qualisys_keypoints, qualisys_labels)
    qualisys_keypoints = filter_keypoints_median_butter(
        keypoints=qualisys_keypoints, sampling_rate=100, cutoff=7, order=2, gap_size=0.25
    )

    np.savez(out_filename_qualisys_keypoints, labels=qualisys_labels, keypoints=qualisys_keypoints)
    print(
        f"qualisys keypoints saved to: {out_filename_qualisys_keypoints} with shape: {qualisys_keypoints.shape}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Qualisys preprocessing")
    parser.add_argument(
        "recording_paths", nargs="+", help="<participant>/<name> (several can be given)"
    )
    args = parser.parse_args()

    for recording_path in args.recording_paths:
        print(f"\n=== {recording_path}: qualisys ===")
        preprocess_qualisys(recording_path)
