"""Launch the Textual training dashboard prototype."""
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from autoencoders.training.textual_dashboard import run_textual_training_dashboard


if __name__ == "__main__":
    run_textual_training_dashboard()
