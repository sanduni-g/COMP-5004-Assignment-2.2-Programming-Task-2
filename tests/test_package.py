"""Smoke tests: every module in the required package layout imports cleanly."""

import importlib

import pytest

import numcompute_stream

MODULES = [
    "benchmarking",
    "io",
    "metrics",
    "optim",
    "pipeline",
    "preprocessing",
    "rank",
    "sort_search",
    "stats",
    "stream",
    "tree",
    "utils",
    "visualise",
]


@pytest.mark.parametrize("name", MODULES)
def test_module_is_importable(name):
    module = importlib.import_module(f"numcompute_stream.{name}")
    assert getattr(numcompute_stream, name) is module
