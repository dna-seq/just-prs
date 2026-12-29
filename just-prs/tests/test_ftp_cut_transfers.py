"""EBI at times refuses a connection or cuts a transfer: the sheet and list readers retry it.

A real HTTP server on localhost announces the full length and closes the connection halfway,
which is what EBI did on 2026-12-29 (1,575,707 of 2,723,037 bytes of a metadata sheet).
"""

from __future__ import annotations

import gzip
import threading
from collections import Counter
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import polars as pl
import pytest

from just_prs import ftp

ROWS = 5000
SHEET = "Polygenic Score (PGS) ID,Trait\n" + "".join(f'PGS{i:06d},"trait, {i}"\n' for i in range(ROWS))
SCORING = "#pgs_id=PGS000001\nrsID\teffect_allele\teffect_weight\n" + "".join(
    f"rs{i}\tA\t{i / 7}\n" for i in range(ROWS)
)
BODIES = {
    "/metadata/pgs_all_metadata_scores.csv": SHEET.encode(),
    "/pgs_scores_list.txt": "".join(f"PGS{i:06d}\n" for i in range(ROWS)).encode(),
    "/scores/PGS000001/ScoringFiles/Harmonized/PGS000001_hmPOS_GRCh38.txt.gz": gzip.compress(SCORING.encode()),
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
