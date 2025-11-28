import numpy as np
import os
import random
from collections import defaultdict

def get_paths(parent_directory):
    """
    Gets paths of scans from the directory of scans sorted by label (AD, MCI, CN) as subfolders.
    """
    dir_labels = ["AD", "MCI", "CN"]
    subjects = defaultdict(list)

    for i in dir_labels:
        dir_path = os.path.join(parent_directory, i)
        file_names = os.listdir(dir_path)
        for f in file_names:
            subj = "_".join(f.split("_")[2:5])
            p = os.path.join(dir_path, f)
            subjects[subj].append(p)
    return subjects

def get_paths_unsorted(parent_directory):
    """
    Gets paths of scans from the directory of scans without the scans sorted by label.
    """
    subjects = defaultdict(list)

    file_names = os.listdir(parent_directory)
    for f in file_names:
        subj = "_".join(f.split("_")[2:5])
        p = os.path.join(parent_directory, f)
        subjects[subj].append(p)
    return subjects


def split_by_subject(subjects, ratio=0.7):
    """
    ratio: Percent of subjects in train dataset.
    """
    train = []
    val = []
    train_labels = []
    val_labels = []

    for s in subjects:
        if random.uniform(0, 1) <= ratio:
            train.extend(subjects[s])
            train_labels.extend(get_labels_from_subject(subjects[s]))
        else:
            val.extend(subjects[s])
            val_labels.extend(get_labels_from_subject(subjects[s]))
    return train, val, train_labels, val_labels


def get_labels_from_subject(paths):
    dir_labels = ["AD", "MCI", "CN"]
    labels = []
    for p in paths:
        if "AD" in p:
            labels.append(0)
        elif "MCI" in p:
            labels.append(1)
        elif "CN" in p:
            labels.append(2)
    return labels