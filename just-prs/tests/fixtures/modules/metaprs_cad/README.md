# Coronary artery disease metaPRS, by two routes

One published polygenic score, carried twice in one module so the two 0.12 routes into a prediction model can be
compared term by term:

- **`metaprs_cad_supplement`**, a **local** model in `model_terms.csv`, drafted by `draft-model-terms` from a
  transcription of the paper's supplementary Table S3;
- **`metaprs_cad_catalog`**, a **bound** model: `pgs.csv` binds the PGS Catalog's copy of the same score, PGS002262,
  and `enrich` materializes its terms into `catalog_score_terms.csv`.

The score is the 540-variant metaPRS for coronary artery disease of Lu X et al., *A polygenic risk score improves risk
stratification of coronary artery disease: a large-scale prospective Chinese cohort study*, Eur Heart J 2022;43(18):
1702-1711, PMID 35195259, doi:10.1093/eurheartj/ehac093. It was trained and evaluated in Chinese cohorts, so `pgs.csv`
says `training_ancestry=EAS` and `research_tier=research_only`.

Both models are additive (`link=identity`) with no intercept: the consumer counts each term's effect allele (0, 1 or 2)
in a genome and sums count × coefficient. A missing genotype is reported as missing, never imputed. Nothing here
turns the sum into a risk.

## Where the inputs came from

- **The supplement.** The paper's Table S3, as transcribed by hand into `metaprs_weights.tsv` in
  `dianguan0105/Custom-Personal-Genome-Interpretation` (commit `15fe28a`, MIT licence for the transcription). The
  file is not carried here: `draft-model-terms` reads a local file and writes the rows. The paper states no licence
  for its supplement (PubMed lists author copyright and no licence), so the module's `licensing.csv` row for it
  leaves the terms empty, and unknown terms warn without gating. The transcription repository's MIT licence covers
  the transcription work, not the paper's table.
- **The Catalog.** `PGS002262_hmPOS_GRCh38.txt.gz` from the Catalog's FTP (its record PGP000289 names the same paper),
  under the Catalog's terms: cite it, and follow any restriction the authors set (EBI Terms of Use). `enrich` writes
  the Catalog's floor and the score's own row.

## How it was built

Every command below was run, in this order, on 2026-12-15 (just-dna-enricher and just-dna-compiler from the 0.12
branch).

```bash
# 1. the local model, from the paper's table (online: Ensembl's snapshot, then its live API for misses)
just-dna-enricher draft-model-terms reference_examples/metaprs_cad --file metaprs_weights.tsv \
    --model metaprs_cad_supplement --phenotype "coronary artery disease" \
    --source "Lu 2022 Eur Heart J metaPRS, Table S3" --citation pmid:35195259 \
    --use unstated --column coefficient=metaprs_weight
# 2. the curator's decisions on the drafted stubs (below), by hand
# 3. the bound model: pgs.csv written by hand, then
just-dna-enricher enrich reference_examples/metaprs_cad \
    --ensembl-cache /data/just-dna-cache/ensembl_variations --no-gnomad --no-clinvar --use unstated
# 4. pin the Catalog score's fingerprint the compile printed in pgs.csv.scoring_digest, then re-attest
just-dna-enricher enrich reference_examples/metaprs_cad --offline \
    --ensembl-cache /data/just-dna-cache/ensembl_variations --use unstated
just-dna-compiler close reference_examples/metaprs_cad
just-dna-compiler compile reference_examples/metaprs_cad out/ --strict
```

`draft-model-terms` reported:

```
540 rows read; 510 terms added
forward 335 (including 0 no_witness), flipped 0, stubbed 175, refused 0, zero dropped 30
zero coefficients dropped: 30 (rs6537746, rs1689800, rs312949, rs9854454, rs12493885 and 25 more)
prs_supplement_palindromic: 57 (rs12027135, rs10890238, rs984222, rs11810571, rs9309245 and 52 more) (stub)
prs_supplement_strand_ambiguous: 118 (rs11206510, rs2815752, rs1514175, rs1555543, rs10745332 and 113 more) (stub)
columns dropped: 1 (gene)
frequency withheld: 510 (maf does not establish effect-allele frequency under this declaration)
```

## The curator's decisions

- **The 175 stubs were filled with the table's own effect allele.** The drafter withholds a strand call per row:
  57 terms are A/T or C/G pairs, and at 118 more sites Ensembl lists enough alleles that both readings of the pair
  fit. The table as a whole answers what a row cannot: of the 335 terms whose strand the drafter could decide, all
  335 were on the forward strand and none was flipped. That is evidence about how this table was written, so the
  curator took it as forward throughout. The Catalog's copy agrees allele for allele on all 540 terms (below).
- **The `maf` column was not copied.** It never exceeds 0.5 over 540 rows, so it is the *minor* allele's frequency,
  not the counted allele's. Copying it would give a consumer a wrong expected dosage on every term where the effect
  allele is the major one.
- **The 30 zero coefficients are absent from the local model** (the drafter drops them; the compiler refuses
  coefficient 0 on a local model) and present in the bound one (the Catalog's file is kept lossless). Summed, they
  contribute nothing either way.
- **The outcome row's conclusion was cleared**, since a scored outcome may not assert a finding.

## What comparing the two routes found

| | Local (supplement) | Bound (Catalog) |
|---|---|---|
| terms | 510 (540 − 30 zeros) | 540 |
| counted allele | equal on every shared term | |
| coefficient | 4 decimal places | 3 decimal places on 17 terms |
| rsID | `rs115696548` | `rs2442752` (the Catalog's harmonized id) |

- **17 coefficients differ by rounding** (largest difference 0.0004; e.g. rs10757274: 0.1712 against 0.171). The
  Catalog copy carries three decimal places where the transcription carries four. Which one the paper prints is not
  settled here: the supplement itself was not read.
- **One term carries two names.** The paper's `rs115696548` was merged into `rs2442752`. The Catalog's harmonization
  uses the current id, while the drafted row keeps the paper's. `enrich` reports the merge
  (`rsid_currency`: "rs115696548 has been merged into rs2442752 — the locus is unchanged") and never rewrites it.
- **Two checks count strand ambiguity differently, by design.** The drafter calls 57 terms palindromic from the
  paper's own allele pair. The compiler cannot see `other_allele` (`model_terms.csv` has no such column), and judges a
  term strand-ambiguous only at a biallelic A/T or C/G site, which gives 23. At a site with more alleles it withholds.

## What building it broke

- **The Catalog half was refused outright on the 0.12 branch as first built.** PGS002262's `weight_type` is
  `metaPRS`, free text the materializer's closed list did not know. Over all 7,037 Catalog scores there are 31
  distinct labels, and about 80 scores carried one outside that list. Fixed before the cut (e3a528c1): only a label
  that names an odds or hazard ratio outside a log refuses; any other is read as the additive `effect_weight` the
  scoring-file format defines, and named in its own warning line.
- **EBI's FTP refused HTTPS connections intermittently** through 2026-12-14 and 15. The client's retry got through:
  attempt 1 of 3 was refused, attempt 2 succeeded.
- **The count lines survived a second lap** (RM554): the offline re-attest repeated the weight-label line and the
  per-score counts from the stored table.
