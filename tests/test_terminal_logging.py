import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from train.common.terminal_logging import tee_terminal_to_log


def test_tee_stream_exposes_terminal_methods(tmp_path):
    with tee_terminal_to_log(log_dir=tmp_path, prefix="terminal_logging_test"):
        assert hasattr(sys.stdout, "isatty")
        assert hasattr(sys.stderr, "isatty")
        assert isinstance(sys.stdout.isatty(), bool)
        assert isinstance(sys.stderr.isatty(), bool)
        assert isinstance(sys.stderr.fileno(), int)
