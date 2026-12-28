"""Exercise the async copy guard without initializing the accelerator runtime."""

import runpy
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2] / "vllm_ascend"


class TestG5T4A(unittest.TestCase):
    def test_opt_in(self):
        env = runpy.run_path(str(ROOT / "envs.py"))["env_variables"]["A5_G5T4A"]
        with patch.dict("os.environ", {}, clear=True):
            self.assertFalse(env())
        with patch.dict("os.environ", A5_G5T4A="1"):
            self.assertTrue(env())
        with patch.dict("os.environ", A5_G5T4A="invalid"):
            with self.assertRaises(ValueError):
                env()

    def test_async_output_lifetimes(self):
        class Tensor:
            def __init__(self, device):
                self.device = SimpleNamespace(type=device)
                self.record_stream = Mock()

        with patch.dict("sys.modules", torch=SimpleNamespace(Tensor=Tensor)):
            record = runpy.run_path(str(ROOT / "worker/g5t4a.py"))["record_output_stream"]
        tokens, probs, counts, host = Tensor("npu"), Tensor("npu"), Tensor("npu"), Tensor("cpu")
        stream = object()
        record(stream, tokens, (probs, host, None), counts)
        for tensor in (tokens, probs, counts):
            tensor.record_stream.assert_called_once_with(stream)
        host.record_stream.assert_not_called()
        record(stream, tokens, None, None)
        self.assertEqual(tokens.record_stream.call_count, 2)


if __name__ == "__main__":
    unittest.main()
