"""Strand-flipped SNV rows (#16): one decision per row from the panel's site, applied by every matcher.

The type specimen is PGS003429's rsID-crosswalk row: effect ``G`` at chr8:2362286, a site the
1000G panel (and the sample) hold as C>T. Before #16 both sample engines scored that row as
matched with dose 0 (any SNV record is compatible with an SNV row), while the reference scorer
left it unmatched. With the flip table the row is effect ``C`` everywhere.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from just_prs.models import PRSResult
from just_prs.prs import compute_prs, compute_prs_duckdb
from just_prs.strand import (
    STRAND_FLIP_COLUMNS,
    apply_strand_flips,
    decide_strand_flips,
    scoring_rows_for_flips,
)

PGS = "PGS_FLIPTEST"
SITE = ("8", 2362286)


def _pvar_parquet(path: Path, records: list[tuple[str, int, str, str]]) -> Path:
    """A parsed-pvar parquet as ``reference.parse_pvar`` writes it."""
    pl.DataFrame(
        {
            "#CHROM": [r[0] for r in records],
            "POS": [r[1] for r in records],
            "ID": [f"{r[0]}:{r[1]}:{r[2]}:{r[3]}" for r in records],
            "REF": [r[2] for r in records],
            "ALT": [r[3] for r in records],
        },
        schema={"#CHROM": pl.Utf8, "POS": pl.Int64, "ID": pl.Utf8, "REF": pl.Utf8, "ALT": pl.Utf8},
    ).with_row_index("variant_idx").with_columns(
        pl.col("#CHROM").str.replace("(?i)^chr", "").alias("chrom")
    ).write_parquet(path)
    return path


def _scoring(rows: list[dict[str, object]]) -> pl.LazyFrame:
    base: dict[str, object] = {
        "chr_name": SITE[0], "chr_position": SITE[1], "effect_weight": 1.0,
        "other_allele": None, "hm_inferOtherAllele": None,
    }
    frame = pl.DataFrame([{**base, **row} for row in rows])
    return frame.with_columns(
        pl.col("chr_name").cast(pl.Utf8),
        pl.col("chr_position").cast(pl.Int64),
        pl.col("effect_allele").cast(pl.Utf8),
        pl.col("other_allele").cast(pl.Utf8),
        pl.col("hm_inferOtherAllele").cast(pl.Utf8),
        pl.col("effect_weight").cast(pl.Float64),
    ).lazy()


def _flips(tmp_path: Path, scoring: pl.LazyFrame, records: list[tuple[str, int, str, str]]) -> pl.DataFrame:
    pvar = _pvar_parquet(tmp_path / "panel.pvar.parquet", records)
    return decide_strand_flips(scoring_rows_for_flips(scoring, PGS), pvar)


def _genotypes(rows: list[tuple[str, int, str, str, str]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={"chrom": pl.Utf8, "pos": pl.Int64, "ref": pl.Utf8, "alt": pl.Utf8, "GT": pl.Utf8},
        orient="row",
    )


def _both_engines(
    tmp_path: Path,
    genotypes: pl.DataFrame,
    scoring: pl.LazyFrame,
    **kwargs: object,
) -> tuple[PRSResult, PRSResult]:
    parquet = tmp_path / "genotypes.parquet"
    genotypes.write_parquet(parquet)
    polars_result = compute_prs(
        vcf_path="__unused__", scoring_file=scoring, pgs_id=PGS, cache_dir=tmp_path,
        genotypes_lf=genotypes.lazy(), genotype_input_mode="variant_only", **kwargs,  # type: ignore[arg-type]
    )
    duckdb_result = compute_prs_duckdb(
        vcf_path="__unused__", scoring_file=scoring, pgs_id=PGS, cache_dir=tmp_path,
        genotypes_parquet=parquet, genotype_input_mode="variant_only", **kwargs,  # type: ignore[arg-type]
    )
    return polars_result, duckdb_result


def _assert_same(a: PRSResult, b: PRSResult) -> None:
    for field in (
        "score", "variants_matched", "variants_observed", "variants_no_call",
        "variants_allele_mismatch", "variants_unscorable_absent", "variants_assumed_hom_ref",
        "variants_strand_flipped",
    ):
        assert getattr(a, field) == pytest.approx(getattr(b, field)), field


# The site the panel holds as C>T, plus an unrelated record so the sample is not empty.
PANEL_CT = [(SITE[0], SITE[1], "C", "T"), ("1", 1000, "A", "G")]
SPECIMEN_ROW = {"effect_allele": "G", "hm_inferOtherAllele": "C"}


class TestSampleEngines:
    def test_flipped_row_scores_the_complement_in_both_engines(self, tmp_path: Path) -> None:
        scoring = _scoring([SPECIMEN_ROW])
        flips = _flips(tmp_path, scoring, PANEL_CT)
        assert flips.select("effect_allele", "flipped_effect_allele").rows() == [("G", "C")]
        geno = _genotypes([(SITE[0], SITE[1], "C", "T", "0/1"), ("1", 1000, "A", "G", "0/1")])

        # Without the table (today's behaviour): matched, dose 0 — a G is never in a C/T record.
        without = _both_engines(tmp_path, geno, scoring)
        for result in without:
            assert result.variants_matched == 1
            assert result.score == 0.0
            assert result.variants_strand_flipped == 0
        _assert_same(*without)

        # With the table: effect C, one copy in a C/T het.
        with_flips = _both_engines(tmp_path, geno, scoring, strand_flips=flips)
        for result in with_flips:
            assert result.variants_matched == 1
            assert result.score == 1.0
            assert result.variants_strand_flipped == 1
        _assert_same(*with_flips)

    def test_table_as_parquet_path_and_other_score_untouched(self, tmp_path: Path) -> None:
        scoring = _scoring([SPECIMEN_ROW])
        flips_path = tmp_path / "strand_flips.parquet"
        _flips(tmp_path, scoring, PANEL_CT).write_parquet(flips_path)
        geno = _genotypes([(SITE[0], SITE[1], "C", "T", "0/0")])  # C/C: two copies of flipped effect C
        polars_result, duckdb_result = _both_engines(tmp_path, geno, scoring, strand_flips=flips_path)
        assert polars_result.score == duckdb_result.score == 2.0
        # The table is keyed by PGS ID: another score with the same row flips nothing.
        other = compute_prs(
            vcf_path="__unused__", scoring_file=scoring, pgs_id="PGS_OTHER", cache_dir=tmp_path,
            genotypes_lf=geno.lazy(), genotype_input_mode="variant_only", strand_flips=flips_path,
        )
        assert other.score == 0.0
        assert other.variants_strand_flipped == 0

    def test_absent_locus_restored_from_ref_counts_the_flipped_allele(self, tmp_path: Path) -> None:
        """Hom-ref by absence: REF C restored from the universe, flipped effect C ⇒ dose 2."""
        scoring = _scoring([SPECIMEN_ROW])
        flips = _flips(tmp_path, scoring, PANEL_CT)
        universe = tmp_path / "reference_allele_universe.parquet"
        pl.DataFrame({
            "genome_build": ["GRCh38"], "chrom": [SITE[0]], "pos": [SITE[1]],
            "ref": ["C"], "ref_source": ["panel"],
        }).write_parquet(universe)
        geno = _genotypes([("1", 1000, "A", "G", "0/1")])
        restore = {"reference_restoration": True, "reference_universe_path": universe}

        unflipped = _both_engines(tmp_path, geno, scoring, **restore)
        for result in unflipped:
            assert result.variants_assumed_hom_ref == 1
            assert result.score == 0.0  # effect G is not REF C
        flipped = _both_engines(tmp_path, geno, scoring, strand_flips=flips, **restore)
        for result in flipped:
            assert result.variants_assumed_hom_ref == 1
            assert result.score == 2.0
            assert result.variants_strand_flipped == 1
        _assert_same(*flipped)


class TestFlipRule:
    """``decide_strand_flips`` on a tiny pvar parquet: the pgscatalog-match defaults."""

    @staticmethod
    def _decide(tmp_path: Path, rows: list[dict[str, object]], records: list[tuple[str, int, str, str]]) -> set[tuple[object, ...]]:
        table = _flips(tmp_path, _scoring(rows), records)
        assert tuple(table.columns) == STRAND_FLIP_COLUMNS
        return set(table.select("effect_allele", "other_allele", "flipped_effect_allele", "flipped_other_allele").rows())

    def test_biallelic_site_flips_effect_and_one_base_other(self, tmp_path: Path) -> None:
        rows = [{"effect_allele": "G"}, {"effect_allele": "G", "other_allele": "A"}]
        assert self._decide(tmp_path, rows, PANEL_CT) == {("G", None, "C", None), ("G", "A", "C", "T")}

    def test_direct_match_never_flips(self, tmp_path: Path) -> None:
        rows = [{"effect_allele": "C"}, {"effect_allele": "T", "other_allele": "C"}]
        assert self._decide(tmp_path, rows, PANEL_CT) == set()

    def test_disagreeing_one_base_other_holds_the_row(self, tmp_path: Path) -> None:
        # Effect G's complement C is at the site, but the author's other allele C is present
        # as written: the row is on the forward strand with a wrong effect allele, not flipped.
        assert self._decide(tmp_path, [{"effect_allele": "G", "other_allele": "C"}], PANEL_CT) == set()

    def test_multi_base_other_holds_the_row(self, tmp_path: Path) -> None:
        assert self._decide(tmp_path, [{"effect_allele": "G", "other_allele": "AT"}], PANEL_CT) == set()

    def test_palindromic_multiallelic_site_never_flips(self, tmp_path: Path) -> None:
        # Records C>T and C>G at one position: alleles C, G, T (C and G make it palindromic,
        # and three alleles make it multi-allelic). Effect A's complement T is there, A is not.
        records = [(SITE[0], SITE[1], "C", "T"), (SITE[0], SITE[1], "C", "G")]
        assert self._decide(tmp_path, [{"effect_allele": "A"}], records) == set()

    def test_palindromic_biallelic_site_never_flips(self, tmp_path: Path) -> None:
        # At an A/T site every effect allele whose complement is present is itself present,
        # so no row there can flip; effect C (complement G absent) does not flip either.
        records = [(SITE[0], SITE[1], "A", "T")]
        assert self._decide(tmp_path, [{"effect_allele": "T"}, {"effect_allele": "C"}], records) == set()

    def test_par_contig_is_matched_as_x(self, tmp_path: Path) -> None:
        records = [("PAR1", 15000, "C", "T")]
        rows = [{"chr_name": "X", "chr_position": 15000, "effect_allele": "G"}]
        assert self._decide(tmp_path, rows, records) == {("G", None, "C", None)}

    def test_indel_records_do_not_count_as_site_alleles(self, tmp_path: Path) -> None:
        records = [(SITE[0], SITE[1], "C", "CT")]
        assert self._decide(tmp_path, [{"effect_allele": "G"}], records) == set()


def test_apply_keeps_row_order_and_keys_on_alleles(tmp_path: Path) -> None:
    """Two rows at one position, only the one whose alleles are in the table flips; order is kept."""
    from just_prs.prs import _normalize_scoring_columns

    scoring = _scoring([
        {"effect_allele": "T", "other_allele": "C", "effect_weight": 1.0},
        {"effect_allele": "g", "other_allele": "a", "effect_weight": 2.0},
        {"chr_name": "1", "chr_position": 5, "effect_allele": "A", "effect_weight": 3.0},
    ])
    flips = _flips(tmp_path, scoring, PANEL_CT)
    out = apply_strand_flips(_normalize_scoring_columns(scoring), flips).collect()
    assert out["_srow"].to_list() == [0, 1, 2]
    assert out.select("effect_allele", "other_allele", "strand_flipped").rows() == [
        ("T", "C", False), ("C", "T", True), ("A", None, False),
    ]
    assert out["effect_is_snv"].to_list() == [True, True, True]


class TestPublishedTable:
    """``PRSCatalog`` resolves ``<cache>/reference/strand_flips[_<build>].parquet``, pulling once."""

    def test_filename_is_build_aware(self) -> None:
        from just_prs.hf import strand_flips_filename

        assert strand_flips_filename("GRCh38") == "strand_flips.parquet"
        assert strand_flips_filename("GRCh37") == "strand_flips_GRCh37.parquet"

    def test_local_table_is_used_without_a_pull(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        import just_prs.hf as hf_mod
        from just_prs.prs_catalog import PRSCatalog

        def _no_network(*args: object, **kwargs: object) -> None:
            raise AssertionError("a readable local table must not be pulled")

        monkeypatch.setattr(hf_mod, "pull_strand_flips", _no_network)
        table = _flips(tmp_path, _scoring([SPECIMEN_ROW]), PANEL_CT)
        path = tmp_path / "reference" / "strand_flips_GRCh37.parquet"
        path.parent.mkdir(parents=True)
        table.write_parquet(path)
        catalog = PRSCatalog(cache_dir=tmp_path)
        assert catalog.strand_flips_path("GRCh37") == path
        resolved = catalog.resolve_strand_flips(None, "GRCh37")
        assert isinstance(resolved, pl.DataFrame)
        assert resolved.equals(table)
        explicit = table.head(0)
        assert catalog.resolve_strand_flips(explicit, "GRCh37") is explicit

    def test_unpublished_table_degrades_to_no_flips_and_asks_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import just_prs.hf as hf_mod
        from just_prs.prs_catalog import PRSCatalog

        calls: list[str] = []

        def _miss(local_dir: Path, genome_build: str = "GRCh38", **kwargs: object) -> None:
            calls.append(genome_build)
            return None

        monkeypatch.setattr(hf_mod, "pull_strand_flips", _miss)
        catalog = PRSCatalog(cache_dir=tmp_path)
        assert catalog.strand_flips_path("GRCh38") is None
        assert catalog.resolve_strand_flips(None, "GRCh38") is None
        assert calls == ["GRCh38"]


def test_contributions_carry_the_flipped_row(tmp_path: Path) -> None:
    """``extract_prs_contributions`` scores the same flipped row as ``compute_prs_duckdb``."""
    from just_prs.contributions import contributions_match_compute, extract_prs_contributions

    scoring = _scoring([SPECIMEN_ROW, {"chr_name": "1", "chr_position": 1000, "effect_allele": "G", "effect_weight": 0.5}])
    flips = _flips(tmp_path, scoring, PANEL_CT)
    geno = _genotypes([(SITE[0], SITE[1], "C", "T", "0/1"), ("1", 1000, "A", "G", "0/1")])
    parquet = tmp_path / "genotypes.parquet"
    geno.write_parquet(parquet)

    def _extract(table: pl.DataFrame | None, name: str) -> tuple[float, dict[int, dict[str, object]]]:
        result = extract_prs_contributions(
            vcf_path="__unused__", scoring_file=scoring, pgs_id=PGS, cache_dir=tmp_path,
            genotypes_parquet=parquet, genotype_input_mode="variant_only",
            output=tmp_path / f"{name}.parquet", strand_flips=table,
        )
        computed = compute_prs_duckdb(
            vcf_path="__unused__", scoring_file=scoring, pgs_id=PGS, cache_dir=tmp_path,
            genotypes_parquet=parquet, genotype_input_mode="variant_only", strand_flips=table,
        )
        assert contributions_match_compute(result, computed)
        rows = {int(r["pos"]): r for r in result.contributions.collect().iter_rows(named=True)}
        return result.score, rows

    score, rows = _extract(None, "without")
    assert score == 0.5
    assert (rows[SITE[1]]["effect_allele"], rows[SITE[1]]["dosage"], rows[SITE[1]]["strand_flipped"]) == ("G", 0.0, False)

    score, rows = _extract(flips, "with")
    assert score == 1.5
    assert (rows[SITE[1]]["effect_allele"], rows[SITE[1]]["dosage"], rows[SITE[1]]["strand_flipped"]) == ("C", 1.0, True)
    assert rows[1000]["strand_flipped"] is False


class TestReferenceScorer:
    """The reference scorer decides flips from the panel it scans and matches the flipped row.

    A real (tiny) .pgen is written here, as in ``test_reference_row_counts``. Samples carry the
    specimen site as s0 C/C, s1 C/T, s2 T/T, s3 C/C, so effect G read as C scores 2, 1, 0, 2.
    """

    SAMPLES = ["s0", "s1", "s2", "s3"]
    RECORDS = [
        (SITE[0], SITE[1], "C", "T", [0, 1, 2, 0]),
        # Non-PAR X, s2 and s3 men (a haploid call is stored as 0 or 2): s0 C/T, s1 C/C, s2 T, s3 C.
        ("X", 5_000_000, "C", "T", [1, 0, 2, 0]),
        # A palindromic C/G site: effect G is present as written, nothing flips.
        ("1", 500, "C", "G", [0, 1, 2, 1]),
    ]

    @pytest.fixture
    def panel_dir(self, tmp_path: Path) -> Path:
        import numpy as np

        pgenlib = pytest.importorskip("pgenlib")
        zstd = pytest.importorskip("zstandard")
        directory = tmp_path / "panel"
        directory.mkdir()
        stem = directory / "GRCh38_tiny_ALL"
        with pgenlib.PgenWriter(
            str(stem.with_suffix(".pgen")).encode(), len(self.SAMPLES), variant_ct=len(self.RECORDS), nonref_flags=False,
        ) as writer:
            for *_, alt_counts in self.RECORDS:
                writer.append_biallelic(np.array(alt_counts, dtype=np.int8))
        pvar = "#CHROM\tPOS\tID\tREF\tALT\n" + "".join(
            f"{c}\t{p}\t{c}:{p}:{r}:{a}\t{r}\t{a}\n" for c, p, r, a, _ in self.RECORDS
        )
        Path(f"{stem}.pvar.zst").write_bytes(zstd.ZstdCompressor().compress(pvar.encode()))
        stem.with_suffix(".psam").write_text(
            "#IID\tSEX\tSuperPop\tPopulation\n" + "".join(
                f"{s}\t{sex}\tEUR\tCEU\n" for s, sex in zip(self.SAMPLES, [2, 2, 1, 1], strict=True)
            )
        )
        return directory

    @staticmethod
    def _score(tmp_path: Path, panel_dir: Path, rows: list[dict[str, object]]) -> pl.DataFrame:
        from just_prs.reference import compute_reference_prs_polars

        path = tmp_path / "PGS999998.parquet"
        pl.DataFrame(rows).with_columns(
            pl.col("hm_chr").cast(pl.Utf8), pl.col("hm_pos").cast(pl.Int64)
        ).write_parquet(path)
        out = tmp_path / "out"
        out.mkdir(exist_ok=True)
        return compute_reference_prs_polars(
            pgs_id="PGS999998", scoring_file=path, ref_dir=panel_dir, out_dir=out, genome_build="GRCh38",
        ).sort("iid")

    def test_flipped_row_is_matched_and_scored_as_its_complement(self, tmp_path: Path, panel_dir: Path) -> None:
        rows = [
            {"hm_chr": SITE[0], "hm_pos": SITE[1], "effect_allele": "G", "effect_weight": 1.0},
            {"hm_chr": "1", "hm_pos": 500, "effect_allele": "G", "effect_weight": 10.0},
        ]
        scores = self._score(tmp_path, panel_dir, rows)
        # C copies at the specimen (2, 1, 0, 2) + 10 x G copies at the C/G site (0, 1, 2, 1).
        assert scores["score"].to_list() == pytest.approx([2, 11, 20, 12])
        assert scores["variants_matched"].unique().to_list() == [2]
        assert scores["variants_strand_flipped"].unique().to_list() == [1]
        assert scores["scores_version"].unique().to_list() == [4]

    def test_manifest_lists_a_flipped_row_as_the_file_gives_it(self, tmp_path: Path, panel_dir: Path) -> None:
        """The matched-row manifest (#17) keeps the file's alleles and marks the flip."""
        rows = [{"hm_chr": SITE[0], "hm_pos": SITE[1], "effect_allele": "G", "other_allele": "A", "effect_weight": 1.0}]
        self._score(tmp_path, panel_dir, rows)
        manifest = pl.read_parquet(tmp_path / "out" / "matched_rows.parquet")
        assert manifest.select("effect_allele", "other_allele", "strand_flipped", "panel_ref", "panel_alt").rows() == [
            ("G", "A", True, "C", "T"),
        ]

    def test_flipped_row_with_author_other_allele(self, tmp_path: Path, panel_dir: Path) -> None:
        rows = [{"hm_chr": SITE[0], "hm_pos": SITE[1], "effect_allele": "G", "other_allele": "A", "effect_weight": 1.0}]
        scores = self._score(tmp_path, panel_dir, rows)
        assert scores["score"].to_list() == pytest.approx([2, 1, 0, 2])
        assert scores["variants_strand_flipped"].unique().to_list() == [1]

    def test_one_copy_deltas_follow_the_flipped_allele(self, tmp_path: Path, panel_dir: Path) -> None:
        """Effect G read as C on a man's X: s0 C/T, s1 C/C, s2 T, s3 C."""
        rows = [{"hm_chr": "X", "hm_pos": 5_000_000, "effect_allele": "G", "effect_weight": 1.0}]
        scores = self._score(tmp_path, panel_dir, rows)
        assert scores["score_copies"].to_list() == pytest.approx([1, 2, 0, 1])
        assert scores["score_dosage_compensation"].to_list() == pytest.approx([1, 2, 0, 2])
        assert scores["variants_strand_flipped"].unique().to_list() == [1]

    @pytest.mark.xfail(
        strict=True,
        reason=(
            "Known gap, not #16's: when a file has an other_allele column, the reference matcher "
            "requires it on every row, so a row with a null other_allele (flipped or not) stays "
            "unmatched while the sample engines match it by record shape."
        ),
    )
    def test_flipped_row_with_null_other_in_a_file_with_the_column(self, tmp_path: Path, panel_dir: Path) -> None:
        rows = [
            {"hm_chr": SITE[0], "hm_pos": SITE[1], "effect_allele": "G", "other_allele": None, "effect_weight": 1.0},
            {"hm_chr": "1", "hm_pos": 500, "effect_allele": "G", "other_allele": "C", "effect_weight": 10.0},
        ]
        scores = self._score(tmp_path, panel_dir, rows)
        assert scores["score"].to_list() == pytest.approx([2, 11, 20, 12])

    @pytest.mark.parametrize("chunk", ["1", "1000"])
    def test_duckdb_and_polars_matchers_flip_the_same_rows(
        self, tmp_path: Path, panel_dir: Path, monkeypatch: pytest.MonkeyPatch, chunk: str,
    ) -> None:
        from just_prs.prs import _normalize_scoring_columns
        from just_prs.reference import _ResolvedRefPanel, match_scoring_to_pvar, parse_pvar

        monkeypatch.setenv("PRS_SCORING_JOIN_CHUNK_SIZE", chunk)
        rows = [
            {"hm_chr": SITE[0], "hm_pos": SITE[1], "effect_allele": "G", "effect_weight": 1.0},
            {"hm_chr": "1", "hm_pos": 500, "effect_allele": "G", "effect_weight": 1.0},
            {"hm_chr": "X", "hm_pos": 5_000_000, "effect_allele": "T", "effect_weight": 1.0},
        ]
        path = tmp_path / "rows.parquet"
        pl.DataFrame(rows).write_parquet(path)
        scoring = _normalize_scoring_columns(pl.scan_parquet(path))
        panel = _ResolvedRefPanel(panel_dir)
        columns = ["variant_idx", "effect_allele", "effect_is_alt", "counts_row", "strand_flipped"]
        duck = panel.match_scoring(scoring, pgs_id="PGS999998").select(columns).sort(columns)
        plain = match_scoring_to_pvar(parse_pvar(panel.pvar_zst_path), scoring.collect()).select(columns).sort(columns)
        assert duck.equals(plain)
        assert duck.filter("strand_flipped")["effect_allele"].to_list() == ["C"]
        assert duck["counts_row"].sum() == 3

    def test_id_mode_keeps_plink2_behaviour(self, tmp_path: Path, panel_dir: Path) -> None:
        from just_prs.prs import _normalize_scoring_columns
        from just_prs.reference import _ResolvedRefPanel

        path = tmp_path / "rows.parquet"
        pl.DataFrame([{"hm_chr": SITE[0], "hm_pos": SITE[1], "effect_allele": "G", "other_allele": "A", "effect_weight": 1.0}]).write_parquet(path)
        matched = _ResolvedRefPanel(panel_dir).match_scoring(
            _normalize_scoring_columns(pl.scan_parquet(path)), match_mode="id", pgs_id="PGS999998",
        )
        assert matched.height == 0

    def test_backfill_recounts_a_pre_flip_cache_with_flips(self, tmp_path: Path, panel_dir: Path) -> None:
        """``backfill_reference_quality_metadata`` never reuses match counts made before #16."""
        from just_prs.reference import backfill_reference_quality_metadata
        from just_prs.scoring import scoring_parquet_path

        pgs_id = "PGS999998"
        rows = [{"hm_chr": SITE[0], "hm_pos": SITE[1], "effect_allele": "G", "effect_weight": 1.0}]
        scores = self._score(tmp_path, panel_dir, rows)
        cache = tmp_path / "cache"
        scoring_path = scoring_parquet_path(pgs_id, cache / "scores", "GRCh38")
        scoring_path.parent.mkdir(parents=True)
        pl.DataFrame(rows).with_columns(pl.col("hm_pos").cast(pl.Int64)).write_parquet(scoring_path)
        cached = cache / "reference_scores" / "1000g" / pgs_id / "scores.parquet"
        cached.parent.mkdir(parents=True)
        # A version-3 file: matched without flips (0 rows), no variants_strand_flipped column.
        scores.drop("variants_strand_flipped").with_columns(
            pl.lit(0).alias("variants_matched"), pl.lit(0.0).alias("match_rate"),
            pl.lit(3, dtype=pl.Int32).alias("scores_version"),
        ).write_parquet(cached)

        result = backfill_reference_quality_metadata([pgs_id], panel_dir, cache, output_subdir="trial")
        outcome = result.outcomes[0]
        assert (outcome.variants_matched, outcome.match_rate, outcome.variants_strand_flipped) == (1, 1.0, 1)
        assert result.quality_df["variants_strand_flipped"].to_list() == [1]
        rewritten = pl.read_parquet(cached)
        assert rewritten["variants_strand_flipped"].unique().to_list() == [1]
        # The scores were not recomputed, so the file stays stale for the next batch.
        assert rewritten["scores_version"].unique().to_list() == [3]


class TestSampleScoreFingerprints:
    """A published sample score made without a score's flip rows is stale once the table lists it."""

    @staticmethod
    def _scoring_parquet(scores: Path, pgs_id: str) -> Path:
        path = scores / f"{pgs_id}_hmPOS_GRCh38.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame({
            "hm_chr": [SITE[0]], "hm_pos": [SITE[1]], "effect_allele": ["G"], "effect_weight": [1.0],
        }).write_parquet(path)
        return path

    def test_no_flip_rows_keep_the_pre_16_digest(self, tmp_path: Path) -> None:
        import hashlib

        from just_prs.sample_scores.fingerprints import scoring_file_fingerprint

        path = self._scoring_parquet(tmp_path / "scores", PGS)
        # The version-1 digest as it was computed before #16: header, name, bytes.
        legacy = hashlib.sha256()
        legacy.update(b"scoring_file_fingerprint_v1\n")
        legacy.update(path.name.encode() + b"\n")
        legacy.update(path.read_bytes())
        assert scoring_file_fingerprint(path) == legacy.hexdigest()
        empty = pl.DataFrame(schema=dict.fromkeys(STRAND_FLIP_COLUMNS, pl.Utf8))
        assert scoring_file_fingerprint(path, empty) == legacy.hexdigest()

    def test_flip_rows_change_the_digest_in_any_order(self, tmp_path: Path) -> None:
        from just_prs.sample_scores.fingerprints import scoring_file_fingerprint

        path = self._scoring_parquet(tmp_path / "scores", PGS)
        rows = pl.concat([
            _flips(tmp_path, _scoring([SPECIMEN_ROW]), PANEL_CT),
            _flips(tmp_path, _scoring([{"effect_allele": "G", "other_allele": "A"}]), PANEL_CT),
        ])
        with_flips = scoring_file_fingerprint(path, rows)
        assert with_flips != scoring_file_fingerprint(path)
        assert scoring_file_fingerprint(path, rows.reverse()) == with_flips
        assert scoring_file_fingerprint(path, rows.head(1)) != with_flips

    def test_engine_and_lookup_agree_and_ignore_other_scores(self, tmp_path: Path) -> None:
        from just_prs.sample_scores.engine import _scoring_fingerprint_for
        from just_prs.sample_scores.fingerprints import scoring_file_fingerprint
        from just_prs.sample_scores.lookup import _optional_scoring_fingerprint
        from just_prs.strand import flips_for_score

        scores = tmp_path / "scores"
        path = self._scoring_parquet(scores, PGS)
        self._scoring_parquet(scores, "PGS_OTHER")
        flips = _flips(tmp_path, _scoring([SPECIMEN_ROW]), PANEL_CT)
        table = tmp_path / "reference" / "strand_flips.parquet"
        table.parent.mkdir()
        flips.write_parquet(table)

        expected = scoring_file_fingerprint(path, flips_for_score(flips, PGS))
        assert expected != scoring_file_fingerprint(path)
        assert _scoring_fingerprint_for(PGS, "GRCh38", scores, {}, flips) == expected
        assert _optional_scoring_fingerprint(PGS, "GRCh38", scores, tmp_path) == expected
        other = scores / "PGS_OTHER_hmPOS_GRCh38.parquet"
        assert _scoring_fingerprint_for("PGS_OTHER", "GRCh38", scores, {}, flips) == scoring_file_fingerprint(other)

    def test_worker_scores_and_fingerprints_with_the_table(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from just_prs.sample_scores.checkpoints import CheckpointMeta
        from just_prs.sample_scores.engine import (
            CheckpointWork, PreparedSample, WorkerWorkOrder, run_worker,
        )
        from just_prs.sample_scores.fingerprints import scoring_file_fingerprint
        from just_prs.sample_scores.models import UNRESTORED_PROFILE_ID, SampleRecord
        from just_prs.strand import flips_for_score

        monkeypatch.setattr("just_prs.sample_scores.engine.recycle_reason", lambda snap, budget_bytes=None: None)
        genome = tmp_path / "anton.parquet"
        _genotypes([(SITE[0], SITE[1], "C", "T", "0/1"), ("1", 1000, "A", "G", "0/1")]).write_parquet(genome)
        scores = tmp_path / "scores"
        path = self._scoring_parquet(scores, PGS)
        flips = _flips(tmp_path, _scoring([SPECIMEN_ROW]), PANEL_CT)
        table = tmp_path / "reference" / "strand_flips.parquet"
        table.parent.mkdir()
        flips.write_parquet(table)
        record = SampleRecord(
            sample_id="anton", aliases=[], display_name="anton", license="CC0", publication_allowed=True,
            consent_basis="test", source_sha256="a" * 64, genotype_sha256_v1="b" * 64,
        )
        meta = CheckpointMeta(
            checkpoint_key="flips", score_profile_id=UNRESTORED_PROFILE_ID, pgs_ids=[PGS],
            scoring_set_fingerprint="deferred", sample_set_genotype_fingerprint="g" * 64, n_rows=1,
        )
        order = WorkerWorkOrder(
            cache_dir=str(tmp_path), scores_cache=str(scores), profile_id=UNRESTORED_PROFILE_ID,
            genome_build="GRCh38", reference_restoration=False, strand_flips_path=str(table),
            samples=[PreparedSample(record=record, parquet_path=str(genome), vcf_path="anton.vcf")],
            checkpoints=[CheckpointWork(meta=meta, scoring_fingerprints={})],
            just_prs_version="0.0.0", computed_at="2026-12-23T00:00:00+00:00",
        )
        report = run_worker(order)
        assert report.n_ok == 1
        parts = list((tmp_path / "sample_scores" / "parts" / "runtime" / UNRESTORED_PROFILE_ID).glob("*.parquet"))
        assert len(parts) == 1
        row = pl.read_parquet(parts[0]).row(0, named=True)
        assert row["score"] == pytest.approx(1.0)
        assert row["scoring_fingerprint"] == scoring_file_fingerprint(path, flips_for_score(flips, PGS))


def test_builder_streams_scoring_parquets_into_one_table(tmp_path: Path) -> None:
    """``build_strand_flip_table`` over a tiny cache equals the per-score decision, file by file."""
    from just_prs.strand import build_strand_flip_table

    scores = tmp_path / "scores"
    scores.mkdir()
    records = [
        *PANEL_CT,
        ("1", 500, "C", "G"),            # palindromic: never flips
        ("2", 700, "A", "C"),            # biallelic A/C
        ("3", 900, "C", "T"), ("3", 900, "C", "G"),  # multi-allelic
        ("PAR2", 155_700_000, "A", "G"),  # named X by the matcher
    ]
    pvar = _pvar_parquet(tmp_path / "panel.pvar.parquet", records)

    def _file(pgs_id: str, rows: list[tuple[str, int, str, str | None]]) -> pl.LazyFrame:
        frame = pl.DataFrame(
            rows, schema={"hm_chr": pl.Utf8, "hm_pos": pl.Int64, "effect_allele": pl.Utf8, "other_allele": pl.Utf8},
            orient="row",
        ).with_columns(pl.lit(1.0).alias("effect_weight"))
        frame.write_parquet(scores / f"{pgs_id}_hmPOS_GRCh38.parquet")
        return frame.lazy()

    a = _file("PGS000001", [(SITE[0], SITE[1], "G", None), ("1", 500, "G", None), ("2", 700, "T", "G")])
    b = _file("PGS000002", [("3", 900, "A", None), ("X", 155_700_000, "T", "C"), ("2", 700, "A", "C")])
    c = _file("PGS000003", [("2", 700, "G", "T"), ("chr2", 700, "G", "TT")])
    (scores / "PGS000004_hmPOS_GRCh38.parquet").write_bytes(b"not a parquet")
    _file("PGS000005", [])  # a score with no rows
    out = tmp_path / "percentiles" / "strand_flips.parquet"

    lines: list[str] = []
    stats = build_strand_flip_table(scores, pvar, out, "GRCh38", batch_rows=2, progress_every=2, log=lines.append)
    table = pl.read_parquet(out)
    expected = pl.concat([
        decide_strand_flips(scoring_rows_for_flips(lf, pgs_id), pvar)
        for lf, pgs_id in ((a, "PGS000001"), (b, "PGS000002"), (c, "PGS000003"))
    ])
    key = ["pgs_id", "chrom", "pos", "effect_allele"]
    assert table.sort(key).equals(expected.sort(key))
    assert set(table.select("pgs_id", "effect_allele", "flipped_effect_allele", "flipped_other_allele").rows()) == {
        ("PGS000001", "G", "C", None),     # the specimen
        ("PGS000001", "T", "A", "C"),      # A/C site, effect T other G
        ("PGS000002", "T", "A", "G"),      # PAR2 as X
        ("PGS000003", "G", "C", "A"),      # A/C site, effect G other T
    }
    assert (stats.n_files, stats.n_ok, stats.n_failed, stats.failed_ids) == (5, 4, 1, ["PGS000004"])
    assert (stats.n_flips, stats.n_scores_with_flips) == (4, 3)
    assert any("4/5 scoring files" in line for line in lines)
    assert not (out.parent / "_strand_flips_work_GRCh38").exists()


def test_runtime_rows_carry_the_flip_count_and_old_parts_still_load(tmp_path: Path) -> None:
    """A part written before #16 has no ``variants_strand_flipped``; it compacts and hydrates as 0."""
    from just_prs.sample_scores.checkpoints import CheckpointMeta, compact_runtime_parts, write_runtime_part
    from just_prs.sample_scores.models import SCORE_PROFILES, UNRESTORED_PROFILE_ID, SampleRecord
    from just_prs.sample_scores.publish import runtime_row_from_result
    from just_prs.sample_scores.store import lookup_runtime_row

    scoring = _scoring([SPECIMEN_ROW])
    geno = _genotypes([(SITE[0], SITE[1], "C", "T", "0/1")])
    result = compute_prs(
        vcf_path="__unused__", scoring_file=scoring, pgs_id=PGS, cache_dir=tmp_path, genotypes_lf=geno.lazy(),
        genotype_input_mode="variant_only", strand_flips=_flips(tmp_path, scoring, PANEL_CT),
    )
    profile = SCORE_PROFILES[UNRESTORED_PROFILE_ID]
    record = SampleRecord(
        sample_id="anton", aliases=[], display_name="anton", license="CC0", publication_allowed=True,
        consent_basis="test", source_sha256="a" * 64, genotype_sha256_v1="b" * 64,
    )

    def _part(pgs_id: str, drop_column: bool) -> None:
        row = runtime_row_from_result(
            result.model_copy(update={"pgs_id": pgs_id}), sample=record, profile=profile,
            scoring_fingerprint_value="f" * 64, reference_universe_fp=None,
            just_prs_version="0.0.0", computed_at="2026-12-23T00:00:00+00:00",
        )
        frame = pl.DataFrame([row.model_dump()])
        if drop_column:
            frame = frame.drop("variants_strand_flipped")
        meta = CheckpointMeta(
            checkpoint_key=f"key-{pgs_id}", score_profile_id=UNRESTORED_PROFILE_ID, pgs_ids=[pgs_id],
            scoring_set_fingerprint="s" * 64, sample_set_genotype_fingerprint="g" * 64, n_rows=1, n_ok=1,
        )
        write_runtime_part(frame, tmp_path, meta)

    _part("PGS_NEW", drop_column=False)
    _part("PGS_OLD", drop_column=True)
    compact_runtime_parts(tmp_path)
    keys = {"sample_id": "anton", "scoring_build": "GRCh38", "score_profile_id": UNRESTORED_PROFILE_ID, "cache_dir": tmp_path}
    new = lookup_runtime_row(pgs_id="PGS_NEW", **keys)
    old = lookup_runtime_row(pgs_id="PGS_OLD", **keys)
    assert new is not None and old is not None
    assert (new.variants_strand_flipped, old.variants_strand_flipped) == (1, None)
    assert new.to_prs_result().variants_strand_flipped == 1
    assert old.to_prs_result().variants_strand_flipped == 0


class TestRemainingCallers:
    """The array path and the plot result cache follow the same table (#16)."""

    def test_array_scoring_applies_an_explicit_table(self, tmp_path: Path) -> None:
        from just_prs.array_scoring import compute_array_prs

        # A 23andMe C/T het at the site; the file gives the row as G on the other strand.
        src = tmp_path / "genome.txt"
        src.write_text(
            "# rsid\tchromosome\tposition\tgenotype\n"
            f"rs1\t{SITE[0]}\t{SITE[1]}\tCT\n"
            "rs2\t1\t1000\tAG\n"
        )
        scoring = _scoring([SPECIMEN_ROW])
        flips = _flips(tmp_path, scoring, PANEL_CT)
        common = dict(
            array_path=src, scoring_file=scoring, genome_build="GRCh38", cache_dir=tmp_path,
            pgs_id=PGS, ld_proxy=False, maf_fill=False, chip="unknown",
        )
        without = compute_array_prs(**common, strand_flips=flips.head(0))
        with_flips = compute_array_prs(**common, strand_flips=flips)
        assert without.score == 0.0
        assert with_flips.score == 1.0
        assert with_flips.variants_strand_flipped == 1

    def test_plot_cache_key_changes_only_when_a_table_is_present(self, tmp_path: Path) -> None:
        from just_prs.cli import _result_cache_key, _scoring_cache_token

        vcf = tmp_path / "s.vcf"
        vcf.write_text("##fileformat=VCFv4.2\n")
        historical = _result_cache_key(vcf, PGS, "GRCh38", "EUR", "off")
        assert _result_cache_key(vcf, PGS, "GRCh38", "EUR", _scoring_cache_token(False, "")) == historical
        flipped = _result_cache_key(vcf, PGS, "GRCh38", "EUR", _scoring_cache_token(False, "flips-10-1"))
        assert flipped != historical
        assert flipped != _result_cache_key(vcf, PGS, "GRCh38", "EUR", _scoring_cache_token(False, "flips-10-2"))


class TestTableFreshness:
    """A host keeps its table and asks HF again only once per max age (real HF, #16)."""

    def test_local_table_kept_and_stamped_while_hf_has_none_newer(self, tmp_path: Path) -> None:
        from just_prs.hf import ensure_strand_flips, strand_flips_filename

        ref_dir = tmp_path / "reference"
        ref_dir.mkdir()
        table = _flips(tmp_path, _scoring([SPECIMEN_ROW]), PANEL_CT)
        local = ref_dir / strand_flips_filename("GRCh38")
        table.write_parquet(local)
        before = (local.read_bytes(), local.stat().st_mtime_ns)

        assert ensure_strand_flips(ref_dir, "GRCh38", max_age_hours=24) == local
        stamp = ref_dir / f".{local.name}.checked_at"
        assert stamp.exists()
        assert (local.read_bytes(), local.stat().st_mtime_ns) == before
        # Within the period the stamp answers; an unreachable repo changes nothing either.
        assert ensure_strand_flips(ref_dir, "GRCh38", max_age_hours=24, repo_id="just-dna-seq/no-such-repo") == local
        assert ensure_strand_flips(ref_dir, "GRCh38", max_age_hours=0, repo_id="just-dna-seq/no-such-repo") == local
        assert (local.read_bytes(), local.stat().st_mtime_ns) == before

    def test_no_local_table_and_none_published_is_none(self, tmp_path: Path) -> None:
        from just_prs.hf import ensure_strand_flips

        assert ensure_strand_flips(tmp_path / "reference", "GRCh37", repo_id="just-dna-seq/no-such-repo") is None


class TestChunkedDuckdb:
    @pytest.mark.parametrize("chunk", ["1", "2", "1000"])
    def test_chunked_join_flips_the_same_rows(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chunk: str
    ) -> None:
        """Chunks are sliced before the flip join; every slice sees its own flipped rows."""
        # Five rows; rows 2 and 4 are the reverse-strand specimen at two C>T sites.
        rows = [
            {"chr_name": "1", "chr_position": 1000, "effect_allele": "G", "other_allele": "A"},
            {"chr_name": SITE[0], "chr_position": SITE[1], "effect_allele": "G"},
            {"chr_name": "1", "chr_position": 3000, "effect_allele": "T", "other_allele": "C"},
            {"chr_name": "2", "chr_position": 4000, "effect_allele": "G"},
            {"chr_name": "1", "chr_position": 5000, "effect_allele": "A", "other_allele": "G"},
        ]
        scoring = _scoring(rows)
        panel = [
            ("1", 1000, "A", "G"), (SITE[0], SITE[1], "C", "T"), ("1", 3000, "C", "T"),
            ("2", 4000, "C", "T"), ("1", 5000, "G", "A"),
        ]
        flips = _flips(tmp_path, scoring, panel)
        assert flips.height == 2
        geno = _genotypes([
            ("1", 1000, "A", "G", "0/1"), (SITE[0], SITE[1], "C", "T", "0/0"),
            ("1", 3000, "C", "T", "1/1"), ("2", 4000, "C", "T", "0/1"), ("1", 5000, "G", "A", "0/1"),
        ])
        monkeypatch.setenv("PRS_SCORING_JOIN_CHUNK_SIZE", chunk)
        polars_result, duckdb_result = _both_engines(tmp_path, geno, scoring, strand_flips=flips)
        # 1 (G of A/G het) + 2 (C/C, flipped G) + 2 (T/T) + 1 (flipped G → C in C/T het) + 1 (A of G/A het)
        assert duckdb_result.score == polars_result.score == 7.0
        assert duckdb_result.variants_strand_flipped == 2
        assert duckdb_result.variants_matched == 5
