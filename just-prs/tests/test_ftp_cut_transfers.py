"""EBI at times refuses a connection or cuts a transfer: every reader of it retries.

A real HTTP server on localhost announces the full length and closes the connection halfway,
which is what EBI did on 2026-12-29 (1,575,707 of 2,723,037 bytes of a metadata sheet).
"""

from __future__ import annotations

import gzip
import json
import threading
from collections import Counter
from collections.abc import Iterator
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import polars as pl
import pytest

from just_prs import catalog, ftp, scoring

ROWS = 5000
SHEET = "Polygenic Score (PGS) ID,Trait\n" + "".join(f'PGS{i:06d},"trait, {i}"\n' for i in range(ROWS))
SCORING = "#pgs_id=PGS000001\nrsID\teffect_allele\teffect_weight\n" + "".join(
    f"rs{i}\tA\t{i / 7}\n" for i in range(ROWS)
)
SCORING_PATH = "/scores/PGS000001/ScoringFiles/Harmonized/PGS000001_hmPOS_GRCh38.txt.gz"
BODIES = {
    "/metadata/pgs_all_metadata_scores.csv": SHEET.encode(),
    "/pgs_scores_list.txt": "".join(f"PGS{i:06d}\n" for i in range(ROWS)).encode(),
    SCORING_PATH: gzip.compress(SCORING.encode()),
}


class _Ebi:
    """The server's state: how many GETs of each path to cut, and how many it has seen."""

    def __init__(self) -> None:
        self.cuts = 0
        self.gets: Counter[str] = Counter()


@pytest.fixture
def ebi(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Ebi]:
    state = _Ebi()

    class Handler(BaseHTTPRequestHandler):
        def _head(self) -> bytes:
            if self.path.startswith("/rest/score/PGS000001"):
                # The catalogue's record of a score, naming where its file is.
                files = {"GRCh38": {"positions": f"http://{self.headers['Host']}{SCORING_PATH}"}}
                body = json.dumps({"id": "PGS000001", "ftp_harmonized_scoring_files": files}).encode()
            else:
                body = BODIES[self.path]
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            return body

        def do_HEAD(self) -> None:
            self._head()

        def do_GET(self) -> None:
            state.gets[self.path] += 1
            cut = state.gets[self.path] <= state.cuts
            body = self._head()
            self.wfile.write(body[: len(body) // 2] if cut else body)
            self.close_connection = True

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setattr(ftp, "PGS_FTP_BASE", base)
    monkeypatch.setattr(ftp, "PGS_METADATA_BASE", f"{base}/metadata")
    monkeypatch.setattr(ftp, "PGS_SCORES_LIST_URL", f"{base}/pgs_scores_list.txt")
    monkeypatch.setattr(scoring, "PGSCatalogClient", partial(catalog.PGSCatalogClient, base_url=f"{base}/rest"))
    yield state
    server.shutdown()
    server.server_close()


def test_a_cut_transfer_is_fetched_again_whole(ebi: _Ebi, tmp_path: Path) -> None:
    ebi.cuts = 1
    sheet = ftp.download_metadata_sheet("scores", tmp_path / "scores.parquet")
    assert sheet["Trait"].to_list() == [f"trait, {i}" for i in range(ROWS)]
    assert pl.read_parquet(tmp_path / "scores.parquet").equals(sheet)
    assert ftp.list_all_pgs_ids() == sheet["Polygenic Score (PGS) ID"].to_list()
    scoring = ftp.stream_scoring_file("PGS000001").collect()
    assert scoring["rsID"].to_list() == [f"rs{i}" for i in range(ROWS)]
    assert set(ebi.gets.values()) == {2}


def test_a_transfer_always_cut_raises_an_ordinary_exception_and_caches_nothing(ebi: _Ebi, tmp_path: Path) -> None:
    """Not polars' PanicException, which ``except Exception`` misses."""
    ebi.cuts = 99
    with pytest.raises(Exception) as raised:
        ftp.download_metadata_sheet("scores", tmp_path / "scores.parquet")
    assert isinstance(raised.value, Exception)
    assert set(ebi.gets.values()) == {ftp._FETCH_ATTEMPTS}
    assert list(tmp_path.iterdir()) == []


def test_a_score_whose_lookup_and_file_are_each_cut_once_is_fetched_whole(ebi: _Ebi, tmp_path: Path) -> None:
    """The file a user's score is computed from: one cut used to fail the score after one request."""
    ebi.cuts = 1
    path = scoring.ensure_scoring_file("PGS000001", tmp_path / "scores")
    assert pl.read_parquet(path)["rsID"].to_list() == [f"rs{i}" for i in range(ROWS)]
    assert sorted(ebi.gets.values()) == [2, 2]
    assert [p.name for p in path.parent.iterdir()] == [path.name]


def test_a_score_always_cut_fails_and_leaves_nothing(
    ebi: _Ebi, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(catalog.time, "sleep", lambda _seconds: None)
    ebi.cuts = 99
    with pytest.raises(httpx.TransportError):
        scoring.ensure_scoring_file("PGS000001", tmp_path / "scores")
    assert list(ebi.gets.values()) == [catalog._MAX_CONNECTION_ATTEMPTS]
    assert list((tmp_path / "scores").iterdir()) == []
