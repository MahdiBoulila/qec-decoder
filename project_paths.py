"""Resolve artifacts in the nested research workspace and flat GitHub checkout."""
from pathlib import Path

SOURCE_DIR = Path(__file__).resolve().parent
# The working research folder nests source in qec-pipeline; the published repo is flat.
PROJECT_ROOT = SOURCE_DIR.parent if SOURCE_DIR.name == 'qec-pipeline' else SOURCE_DIR
OUTPUT_DIR = PROJECT_ROOT / 'output'
RUNS_DIR = SOURCE_DIR / 'runs'
