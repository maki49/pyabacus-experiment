"""LCAO linear-response TDDFT."""
from pathlib import Path

# Keep existing lr.<module> imports and command-line entry points working.
_directory = Path(__file__).parent
__path__.extend(str(_directory / name) for name in ("src", "test"))
