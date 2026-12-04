"""Registers the `three_way` pytest marker."""
import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "three_way: validates the three-way computation protocol",
    )
