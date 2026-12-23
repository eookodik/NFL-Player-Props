import os
import re
import subprocess
import tempfile
import textwrap
import unittest
from datetime import datetime, timedelta
from pathlib import Path


WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/collect.yml"
TEXT = WORKFLOW.read_text(encoding="utf-8")


def step_script(name):
    match = re.search(
        rf"      - name: {re.escape(name)}\n.*?        run: \|\n"
        r"((?:          [^\n]*\n|\n)+)",
        TEXT,
        re.DOTALL,
    )
    if not match:
        raise AssertionError(f"Missing run script for {name}")
    return textwrap.dedent(match.group(1))


class WorkflowTests(unittest.TestCase):
    def test_schedule_candidates_select_eastern_windows_in_both_seasons(self):
        crons = re.findall(r"- cron: '([^']+)'", TEXT)
        self.assertEqual(len(crons), 6)
        self.assertTrue(all(cron.split()[0] in {"13", "43"} for cron in crons))
        script = step_script("Check Eastern schedule").replace(
            "datetime.now(timezone.utc)",
            'datetime.fromisoformat(os.environ["TEST_NOW"])',
        )
        for date, expected_hours in (
            ("2026-01-15", {"15", "18", "23"}),
            ("2026-07-15", {"14", "17", "22"}),
        ):
            selected = []
            for cron in crons:
                minute, hour, *_ = cron.split()
                scheduled = datetime.fromisoformat(
                    f"{date}T{int(hour):02}:{int(minute):02}:00+00:00"
                )
                with tempfile.TemporaryDirectory() as directory:
                    output = Path(directory) / "output"
                    env = os.environ | {
                        "EVENT_NAME": "schedule",
                        "SCHEDULE": cron,
                        "TEST_NOW": (scheduled + timedelta(hours=2)).isoformat(),
                        "GITHUB_OUTPUT": str(output),
                    }
                    subprocess.run(["bash", "-e", "-c", script], env=env, check=True)
                    if output.read_text().strip() == "run=true":
                        selected.append(hour)
            self.assertEqual(set(selected), expected_hours)
            self.assertEqual(len(selected), 3)

    def test_manual_run_bypasses_schedule(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            env = os.environ | {
                "EVENT_NAME": "workflow_dispatch",
                "SCHEDULE": "",
                "GITHUB_OUTPUT": str(output),
            }
            subprocess.run(
                ["bash", "-e", "-c", step_script("Check Eastern schedule")],
                env=env,
                check=True,
            )
            self.assertEqual(output.read_text().strip(), "run=true")

    def test_dispatch_success_and_token_failures(self):
        self.assertIn("GH_TOKEN: ${{ secrets.GH_PAT || github.token }}", TEXT)
        self.assertIn("HAS_CROSS_REPO_TOKEN: ${{ secrets.GH_PAT != '' }}", TEXT)
        self.assertIn(
            "- name: Notify Cross-Sport-Parlay-Builder\n"
            "        if: steps.schedule.outputs.run == 'true'",
            TEXT,
        )
        self.assertGreater(
            TEXT.index("- name: Notify Cross-Sport-Parlay-Builder"),
            TEXT.index("- name: Commit and push results"),
        )
        script = step_script("Notify Cross-Sport-Parlay-Builder")
        for has_token, gh_exit, expected_exit, message in (
            ("true", "0", 0, "notified"),
            ("false", "0", 0, "notified"),
            ("false", "1", 0, "::warning::"),
            ("true", "1", 1, "::error::"),
        ):
            with self.subTest(has_token=has_token, gh_exit=gh_exit):
                with tempfile.TemporaryDirectory() as directory:
                    gh = Path(directory) / "gh"
                    args = Path(directory) / "args"
                    gh.write_text(
                        '#!/bin/sh\nprintf "%s\\n" "$@" > "$ARGS"\nexit "$GH_EXIT"\n'
                    )
                    gh.chmod(0o755)
                    env = os.environ | {
                        "PATH": f"{directory}:{os.environ['PATH']}",
                        "ARGS": str(args),
                        "GH_EXIT": gh_exit,
                        "HAS_CROSS_REPO_TOKEN": has_token,
                    }
                    result = subprocess.run(
                        ["bash", "-e", "-c", script],
                        env=env,
                        text=True,
                        capture_output=True,
                    )
                    self.assertEqual(result.returncode, expected_exit)
                    self.assertIn(message, result.stdout)
                    self.assertEqual(
                        args.read_text().splitlines(),
                        [
                            "api",
                            "--method",
                            "POST",
                            "repos/eookodik/Cross-Sport-Parlay-Builder/dispatches",
                            "-f",
                            "event_type=model-updated",
                        ],
                    )


if __name__ == "__main__":
    unittest.main()
