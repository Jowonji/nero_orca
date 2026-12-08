"""D1-L1-OFFLINE-01: offline_infer's process exit code follows its result status."""

from __future__ import annotations

import io
import sys
import unittest
from contextlib import redirect_stdout
from unittest import mock

from lerobot_integration import offline_infer


def _main_with(status: str) -> int:
    argv = ["offline_infer", "--ckpt", "ckpt", "--dataset", "ds"]
    with mock.patch.object(offline_infer, "run", return_value={"status": status}), \
            mock.patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
        try:
            offline_infer.main()
        except SystemExit as exc:
            return int(exc.code or 0)
    return 0


class ExitCodeTest(unittest.TestCase):
    def test_fail_status_exits_nonzero(self):
        self.assertEqual(_main_with("fail"), 1)

    def test_pass_status_exits_zero(self):
        self.assertEqual(_main_with("pass"), 0)


if __name__ == "__main__":
    unittest.main()
