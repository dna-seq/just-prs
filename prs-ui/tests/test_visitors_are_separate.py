"""Two visitors of one server never see, sort or score each other's data."""

import asyncio
from pathlib import Path

import polars as pl
import pytest

from just_prs.normalize import normalize_vcf
from prs_ui import mixin, state

N = 1200


def _genome(tag: str) -> pl.LazyFrame:
    return pl.DataFrame({
        "chrom": ["1"] * N, "pos": list(range(N)), "rsid": [f"{tag}-{i}" for i in range(N)],
        "ref": ["A"] * N, "alt": ["G"] * N, "GT": ["0/1"] * N,
    }).lazy()


def _tags(visitor: state.GenomicGridState) -> set[str]:
    return {row["rsid"].split("-")[0] for row in visitor.lf_grid_rows}


def _visitor(cls: type) -> object:
    return cls(_reflex_internal_init=True)


@pytest.mark.parametrize("cls", [state.GenomicGridState, state.ComputeGridState, state.TraitBrowserState, state.MetadataGridState, state.CurationGridState])
def test_each_visitor_keeps_their_own_table(cls: type) -> None:
    ann, bob = _visitor(cls), _visitor(cls)
    list(ann.set_lazyframe(_genome("ann"), chunk_size=500))
    list(bob.set_lazyframe(_genome("bob"), chunk_size=500))
    base = mixin.LazyFrameGridMixin
    list(base.handle_lf_grid_scroll_end(ann, {}))
    assert len(ann.lf_grid_rows) == 1000 and _tags(ann) == {"ann"}
    list(base.handle_lf_grid_sort(ann, [{"field": "pos", "sort": "desc"}]))
    assert ann.lf_grid_rows[0]["rsid"] == f"ann-{N - 1}"
    list(base.handle_lf_grid_filter(ann, {"items": [{"field": "pos", "operator": "<", "value": "5"}]}))
    assert _tags(ann) == {"ann"} and _tags(bob) == {"bob"}


def test_a_new_table_replaces_the_visitors_old_one(monkeypatch: pytest.MonkeyPatch) -> None:
    from reflex_mui_datagrid.lazyframe_grid import _cache_registry

    visitor = _visitor(state.GenomicGridState)
    list(visitor.set_lazyframe(_genome("first"), chunk_size=500))
    tables = len(_cache_registry)
    list(visitor.set_lazyframe(_genome("second"), chunk_size=500))
    assert len(_cache_registry) == tables and _tags(visitor) == {"second"}

    monkeypatch.setattr(mixin, "MAX_VISITOR_TABLES", 3)
    others = [_visitor(state.GenomicGridState) for _ in range(6)]
    for i, other in enumerate(others):
        list(other.set_lazyframe(_genome(f"v{i}"), chunk_size=500))
    assert sum(mixin.VISITOR_TABLE_MARK in key for key in _cache_registry) <= 3
    list(mixin.LazyFrameGridMixin.handle_lf_grid_scroll_end(others[-1], {}))
    assert _tags(others[-1]) == {"v5"}
    # A visitor whose table was let go gets no rows, never somebody else's.
    list(mixin.LazyFrameGridMixin.handle_lf_grid_scroll_end(others[0], {}))
    assert _tags(others[0]) == {"v0"}


class _Upload:
    def __init__(self, filename: str, text: str) -> None:
        self.filename, self._text = filename, text

    async def read(self) -> bytes:
        return self._text.encode()


def _vcf(genotype: str) -> str:
    return (
        '##fileformat=VCFv4.2\n##reference=GRCh38\n##FORMAT=<ID=GT,Number=1,Type=String,Description="g">\n'
        f"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS\nchr1\t100\t.\tA\tG\t.\tPASS\t.\tGT\t{genotype}\n"
    )


def test_same_file_name_from_two_visitors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The second upload of a ``sample.vcf`` used to replace the first person's genome on disk."""
    monkeypatch.setenv("PRS_UI_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("PRS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(state.GenomicGridState, "_infer_sample_ancestry", lambda self, path, build: {})

    async def nobody(self: object) -> object:
        return
        yield

    monkeypatch.setattr(state.GenomicGridState, "_push_to_consumers", nobody)

    async def upload(visitor: state.GenomicGridState, text: str) -> None:
        async for _ in visitor.handle_vcf_upload([_Upload("sample.vcf", text)]):
            pass

    ann, bob = _visitor(state.GenomicGridState), _visitor(state.GenomicGridState)
    for visitor in (ann, bob):
        visitor.cache_dir = str(tmp_path / "cache")
    asyncio.run(upload(ann, _vcf("0/1")))
    asyncio.run(upload(bob, _vcf("1/1")))
    genotype = [pl.read_parquet(v.normalized_parquet_path)["GT"].to_list() for v in (ann, bob)]
    assert genotype == [["0/1"], ["1/1"]]
    assert ann.vcf_filename == bob.vcf_filename == "sample.vcf"
    assert [s["label"] for s in ann.vcf_samples] == ["sample"]
    before = ann.normalized_parquet_path
    asyncio.run(upload(ann, _vcf("0/1")))  # the same file again is recognised, not normalized anew
    assert ann.normalized_parquet_path == before
