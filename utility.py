from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def get_data_path():
    """Get path to file in data directory"""
    return DATA_DIR