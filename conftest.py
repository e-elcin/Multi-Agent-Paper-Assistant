"""Make the project root importable so tests can `import src...` when pytest is
run from anywhere in the tree."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
