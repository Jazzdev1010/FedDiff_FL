"""Tests for reproducibility helpers."""

from __future__ import annotations

import random

import numpy as np

from feddiff.seeding import client_seed, seed_everything


def test_seeding_is_reproducible():
    seed_everything(1234)
    a_py, a_np = random.random(), np.random.rand()

    seed_everything(1234)
    b_py, b_np = random.random(), np.random.rand()

    assert a_py == b_py
    assert a_np == b_np


def test_different_seeds_diverge():
    seed_everything(1)
    a = np.random.rand()
    seed_everything(2)
    b = np.random.rand()
    assert a != b


def test_client_seed_is_deterministic_and_distinct():
    assert client_seed(0, 3, 7) == client_seed(0, 3, 7)
    assert client_seed(0, 3, 7) != client_seed(0, 3, 8)
    assert client_seed(0, 3, 7) != client_seed(0, 4, 7)
    assert client_seed(1, 3, 7) != client_seed(0, 3, 7)


def test_client_seed_is_a_valid_seed():
    for round_idx in range(5):
        for client_id in range(50):
            value = client_seed(12345, round_idx, client_id)
            assert 0 <= value < 2**31 - 1
