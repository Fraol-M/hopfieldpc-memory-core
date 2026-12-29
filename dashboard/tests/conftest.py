"""Reuse the existing download-free artifact fixtures without editing notebooks."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'notebooks/tests'))
from test_fixed_hopfield_notebook import runtime, threads, analysis_cached_run, sweep_runtime
from test_stepwise_recovery import extensions, paired_source
from test_fixed_memory_explorer import explorer_source, comparison


import pytest


@pytest.fixture(scope='module')
def service(explorer_source, comparison):
    from dashboard.service import DashboardService
    source, data = explorer_source
    return DashboardService(source, '.', comparison['root'], allow_smoke=True, data=data)
