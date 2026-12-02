"""Tests for src.enumerate_paths."""

import numpy as np

from src.enumerate_paths import enumerate_paths


def test_count_T5_D1():
    assert enumerate_paths(5, 1, 3).shape == (16, 5)


def test_count_T20_D1():
    assert enumerate_paths(20, 1, 3).shape == (61, 20)


def test_count_T20_D2():
    assert enumerate_paths(20, 2, 3).shape == (1771, 20)


def test_zero_path_once():
    paths = enumerate_paths(20, 2, 3)
    assert np.sum(np.all(paths == 0, axis=1)) == 1


def test_paths_valid_and_unique():
    paths = enumerate_paths(20, 2, 3)
    assert paths.min() >= 0 and paths.max() <= 3
    assert np.all((paths != 0).sum(axis=1) <= 2)
    assert len(np.unique(paths, axis=0)) == len(paths)
