"""Importing the app must leave Polars' thread pool unstarted.

Reflex forks its server from the process that imported the app. A fork keeps none of the
pool's threads, so a pool started at import leaves every Polars call in the server waiting
forever: the page shows "Loading traits..." while the server still answers pings.
"""

import os
import signal
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc and forks")

_IMPORT_APP = "import just_prs, just_prs.cli, prs_ui.mixin, prs_ui.state, prs_ui.prs_ui\n"

_POOL_THREADS = _IMPORT_APP + """
from pathlib import Path
names = [p.read_text().strip() for p in Path("/proc/self/task").glob("*/comm")]
print([n for n in names if n.startswith("polars-") and n.removeprefix("polars-").isdigit()])
"""

_FORKED_CHILD = _IMPORT_APP + """
import os
import polars as pl
pid = os.fork()
if pid == 0:
    frame = pl.DataFrame({"a": range(300_000)}).lazy().sort("a", descending=True).head(3).collect()
    os._exit(0 if frame["a"].to_list() == [299_999, 299_998, 299_997] else 1)
print(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))
"""


def _run(code: str) -> str:
    process = subprocess.Popen(
        [sys.executable, "-c", code],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
    )
    try:
        out, err = process.communicate(timeout=90)
    except subprocess.TimeoutExpired:
        # A hung forked child outlives its parent unless the whole group goes.
        os.killpg(process.pid, signal.SIGKILL)
        process.communicate()
        raise
    assert process.returncode == 0, err
    return out.strip().splitlines()[-1]


def test_importing_the_app_starts_no_polars_pool() -> None:
    assert _run(_POOL_THREADS) == "[]"


def test_a_forked_server_can_still_use_polars() -> None:
    assert _run(_FORKED_CHILD) == "0"
