#!/usr/bin/env python3

import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForTokenClassification
import sys
import argparse
from datetime import datetime
from pathlib import Path
import copy

from helpers import *
from json_processing import *
from dataset import *
from eval import *
from xlnet_train import *  # KEEP: provides training utilities
from self_train import *

# NOTE:
# - EXPERIMENTS is used only for the fixed train/test mode (when --labeled-path is NOT provided).
# - For leave-one-out mode (when --labeled-path IS provided), the number of runs is N = number of labeled courses.
EXPERIMENTS = 4


def flatten(dictionary):
    flattened = []
    for item in dictionary:
        flattened.extend(dictionary[item])
    return flattened


def double_flatten(dictionary):
    flattened = []
    for item in dictionary:
        for item2 in dictionary[item]:
            flattened.extend(dictionary[item][item2])
    return flattened


def without_keys(d, keys):
    return {x: d[x] for x in d if x not in keys}


if __name__ == "__main__":

    # ----------------------------
    # Reproducibility
    # ----------------------------
    set_seed(0)

    current_datetime = datetime.now()
    timestamp_str = current_datetime.strftime("%Y-%m-%d_%H-%M-%S")

    self_training_type = "p2p"

    # ----------------------------
    # ARGUMENTS
    # ----------------------------
    parser = argparse.ArgumentParser()
    parser.add_argument("-t", "--test-path", type=Path)
    parser.add_argument("-r", "--train-path", type=Path)
    parser.add_argument("-l", "--labeled-path", type=Path)
    parser.add_argument("-v", "--val-path", type=Path, required=True)
    parser.add_argument("-s", "--self-label-1-path", type=Path, required=True)
    parser.add_argument("-e", "--self-label-2-path", type=Path, required=True)
    parser.add_argument("-d", "--distant-path", type=Path)
    parser.add_argument("-o", "--out", type=Path)
    parser.add_argument("-m", "--merge", action="store_true")
    args = parser.parse_args(sys.argv[1:])

    # ============================================================
    # RoBERTa TOKENIZER
    # ============================================================
    MODEL_NAME = "roberta-base"
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, add_prefix_space=True  # important for RoBERTa token classification
    )

    # ----------------------------
    # VALIDATION DATA (dev_set)
    # ----------------------------
    sentences, labels = get_data(args.val_path, args.merge)
    validation_dataset = pd.DataFrame({"sentence": sentences, "word_labels": labels})

    sentences, labels = get_fs_data(args.val_path, args.merge)
    validation_block_datasets = [
        pd.DataFrame({"sentence": sentences[file], "word_labels": labels[file]})
        for file in sentences
    ]

    # ----------------------------
    # SELF-TRAINING DATA
    # ----------------------------
    sentences, labels = get_data(args.self_label_1_path, args.merge)
    self_training_dataset_1 = pd.DataFrame(
        {"sentence": sentences, "word_labels": labels}
    )

    sentences, labels = get_data(args.self_label_2_path, args.merge)
    self_training_dataset_2 = pd.DataFrame(
        {"sentence": sentences, "word_labels": labels}
    )

    self_training_dataset = pd.concat(
        [self_training_dataset_1, self_training_dataset_2]
    ).reset_index(drop=True)

    self_training_set_1 = dataset(self_training_dataset_1, tokenizer, MAX_LEN)
    self_training_set_2 = dataset(self_training_dataset_2, tokenizer, MAX_LEN)
    self_training_set = dataset(self_training_dataset, tokenizer, MAX_LEN)

    self_training_loader_1 = DataLoader(self_training_set_1, **train_params)
    self_training_loader_2 = DataLoader(self_training_set_2, **train_params)
    self_training_loader = DataLoader(self_training_set, **train_params)

    # ----------------------------
    # DATA SPLITS
    # ----------------------------
    if not (args.labeled_path or (args.test_path and args.train_path)):
        parser.error("Neither labeled nor test/train sets specified.")

    # ============================================================
    # Leave-one-out (7 runs) mode: when --labeled-path is provided
    # - Test on one course X
    # - Train on all courses except X
    # - Dev stays fixed from --val-path
    # ============================================================
    if args.labeled_path:
        sentences, labels = get_course_data(args.labeled_path, args.merge)
        course_list = list(sentences.keys())
        N = len(course_list)  # expected 7

        train_datasets = []
        test_datasets = []

        for i in range(N):
            test_course = course_list[i]

            # TEST = held-out course
            test_datasets.append(
                pd.DataFrame(
                    {
                        "sentence": flatten(sentences[test_course]),
                        "word_labels": flatten(labels[test_course]),
                    }
                )
            )

            # TRAIN = all courses except test_course (true leave-one-out)
            train_datasets.append(
                pd.DataFrame(
                    {
                        "sentence": double_flatten(
                            without_keys(sentences, {test_course})
                        ),
                        "word_labels": double_flatten(
                            without_keys(labels, {test_course})
                        ),
                    }
                )
            )

        # DEV = fixed dev_set loaded from args.val_path
        val_datasets = [validation_dataset] * N

        # These are kept for compatibility (not used later in this script's loop)
        test_block_datasetses = [validation_block_datasets] * N
        val_block_datasetses = [validation_block_datasets] * N

        # For logging/saving, use course name per run
        # (each run's test course)
        course_list = [course_list[i] for i in range(N)]

        print(
            f"LOO mode: {N} runs (train on {N-1} courses, test on 1), dev=fixed dev_set"
        )

    # ============================================================
    # Fixed split mode: when --train-path and --test-path are provided
    # ============================================================
    else:
        sentences, labels = get_data(args.test_path, args.merge)
        test_dataset = pd.DataFrame({"sentence": sentences, "word_labels": labels})

        sentences, labels = get_fs_data(args.test_path, args.merge)
        test_block_datasets = [
            pd.DataFrame({"sentence": sentences[file], "word_labels": labels[file]})
            for file in sentences
        ]

        sentences, labels = get_data(args.train_path, args.merge)
        train_dataset = pd.DataFrame({"sentence": sentences, "word_labels": labels})

        train_datasets = [train_dataset] * EXPERIMENTS
        test_datasets = [test_dataset] * EXPERIMENTS
        test_block_datasetses = [test_block_datasets] * EXPERIMENTS
        val_datasets = [validation_dataset] * EXPERIMENTS
        val_block_datasetses = [validation_block_datasets] * EXPERIMENTS
        course_list = [str(i + 1) for i in range(EXPERIMENTS)]

        print(f"Fixed-split mode: {EXPERIMENTS} runs (repeated), dev=fixed dev_set")

    # ============================================================
    # TRAINING LOOP
    # ============================================================
    stats, p2p_stats, val_stats, p2p_val_stats = [], [], [], []

    for experiment_count in range(len(train_datasets)):
        # Log which run/course we're testing on (helps CRC debugging)
        print(f"\n===== RoBERTa TRAINING TRIAL {course_list[experiment_count]} =====")

        training_set = dataset(train_datasets[experiment_count], tokenizer, MAX_LEN)
        testing_set = dataset(test_datasets[experiment_count], tokenizer, MAX_LEN)
        validation_set = dataset(val_datasets[experiment_count], tokenizer, MAX_LEN)

        training_loader = DataLoader(training_set, **train_params)
        testing_loader = DataLoader(testing_set, **test_params)
        validation_loader = DataLoader(validation_set, **valid_params)

        # ========================================================
        # RoBERTa MODEL (drop-in replacement)
        # ========================================================
        model = AutoModelForTokenClassification.from_pretrained(
            MODEL_NAME,
            num_labels=len(id2label),
            id2label=id2label,
            label2id=label2id,
        )
        model.to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

        train_epochs(
            model, optimizer, training_loader, validation_loader, testing_loader, EPOCHS
        )

        # ----------------------------
        # Evaluation
        # ----------------------------
        _, labels_out, preds, chunk_stats = valid(model, testing_loader)
        stats.append(
            {
                "bio": classification_report([labels_out], [preds], output_dict=True),
                "chunk": chunk_stats,
                "concept": eval_concepts(
                    model, [DataLoader(testing_set, **test_params)]
                ),
            }
        )

        if args.out:
            save_path = (
                args.out
                / timestamp_str
                / "roberta"
                / str(course_list[experiment_count])
            )
            save_path.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(save_path)

    print("\n===== FINAL RESULTS =====")
    print(stats)
