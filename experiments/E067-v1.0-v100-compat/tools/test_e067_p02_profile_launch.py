#!/usr/bin/env python3
"""CPU-only checks for the P02 Nsight launch and failure paths."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import e067_p02_sustained as runner


class P02ProfileLaunchTest(unittest.TestCase):
    def test_popen_receives_normal_server_argv(self):
        with patch.object(runner.subprocess, "Popen", return_value=Mock()) as popen:
            runner._start_server(
                profile_forward=False,
                nsys_path=Path("/tmp/profile.nsys-rep"),
                log=Mock(),
                env={},
            )
        argv = popen.call_args.args[0]
        self.assertEqual(argv, [str(runner.SERVER)])

    def test_popen_receives_nsys_argv_and_actual_server_target(self):
        report = Path("/tmp/profile.nsys-rep")
        with patch.object(runner.subprocess, "Popen", return_value=Mock()) as popen:
            runner._start_server(
                profile_forward=True,
                nsys_path=report,
                log=Mock(),
                env={},
            )
        argv = popen.call_args.args[0]
        self.assertEqual(argv, runner._server_command(
            profile_forward=True, nsys_path=report
        ))
        self.assertEqual(argv[-1], str(runner.SERVER))
        self.assertIn("--capture-range=cudaProfilerApi", argv)

    def test_profiler_nonzero_exit_is_failure(self):
        with self.assertRaisesRegex(RuntimeError, "status 19"):
            runner._check_profile_exit(19)

    def test_profile_shutdown_checks_real_child_and_profiler_exit(self):
        proc = Mock(pid=1234, returncode=19)
        proc.wait.return_value = 19
        ps = "2345 1234 python -m sglang.launch_server --port 31767\n"
        with (
            patch.object(runner.subprocess, "check_output", return_value=ps),
            patch.object(runner.os, "kill"),
            patch.object(runner.os, "killpg", side_effect=ProcessLookupError),
        ):
            with self.assertRaisesRegex(RuntimeError, "status 19"):
                runner._stop_profile_server(proc)
        proc.wait.assert_called_once_with(timeout=90)

    def test_missing_report_fails_before_export(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            runner.subprocess, "run"
        ) as run:
            with self.assertRaisesRegex(RuntimeError, "missing or empty"):
                runner._export_nsys_sqlite(
                    Path(tmp) / "absent.nsys-rep", Path(tmp) / "out.sqlite", [123]
                )
            run.assert_not_called()

    def test_report_export_failure_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "capture.nsys-rep"
            report.write_bytes(b"mock report")
            with patch.object(
                runner.subprocess,
                "run",
                side_effect=runner.subprocess.CalledProcessError(2, ["nsys", "export"]),
            ):
                with self.assertRaises(runner.subprocess.CalledProcessError):
                    runner._export_nsys_sqlite(report, Path(tmp) / "out.sqlite", [123])


if __name__ == "__main__":
    unittest.main()
