# Eye and hair colour (HIrisPlex)

Three published multinomial-logistic models in one module, the first real example of 0.12's
`model_terms.csv` with `link=multinomial_logit`:

| model | classes | reference class | variants | first described in |
|---|---|---|---|---|
| `hirisplex_eye` | blue, intermediate, brown | blue | 6 | IrisPlex, Walsh 2011 |
| `hirisplex_hair` | blond, brown, red, black | blond | 22 | HIrisPlex, Walsh 2013 |
| `hirisplex_hair_shade` | light, dark | light | 20 | HIrisPlex, Walsh 2013 |

All three carry the 2014 refit's numbers (below), not those of the paper that first described the model.

Each equation's intercept is a `covariate=constant` row; every other row is one counted allele's
coefficient. The consumer counts the counted allele (0, 1 or 2) in a genome, evaluates each class
equation against the reference class, and softmaxes. The result is a probability per class, never a
certainty, and a missing genotype is reported as missing, never imputed.

## Where the numbers came from

`Supplementary Table 3` of Walsh S et al., *Developmental validation of the HIrisPlex system: DNA-based
eye and hair colour prediction for forensic and anthropological usage*, Forensic Sci Int Genet 2014;
9:150-161, PMID 24528593, doi:10.1016/j.fsigen.2013.12.006. That supplement is the authors' own Excel
prediction tool, and its `macro` sheet carries the three models' parameters in full: an intercept per
class and a coefficient per variant per class. The file is served openly by the publisher's CDN
(`1-s2.0-S1872497313002536-mmc7.xls`, read 2026-12-15).

The same models restated: IrisPlex, Walsh 2011 (PMID 20457092, whose Supplementary Table 3 gives the
eye model as Liu 2009 fitted it, to two decimals); HIrisPlex, Walsh 2013 (PMID 22917817). The 2014
paper refits both on larger sets, so its numbers are the ones a reader of the current tool reproduces,
and they are the ones carried here.

**Who was in the training sets** (section 3.7, p. 158 of the 2014 paper): the eye model, 9,188 people
from eight European countries (`EUR`); the hair models, 1,601 people, of whom 1,551 came from Ireland,
Greece and Poland and 50 from Japan (`EAS|EUR`). The 50 are 3% of the set and all have black hair, so
`EAS` says who was in the training set, not that the hair models were validated in East Asians.

**Not carried: the HIrisPlex-S skin model.** Walsh 2017 (PMID 28500464, Hum Genet, CC BY) publishes
a beta per class for its 36 variants in Table 2, but they are not the prediction model's: the
footnote says each class is measured "versus the rest", so they are five separate binomial fits, while
the model is one multinomial regression over five classes. Its own coefficients and intercepts ("the α
and β for each SNP were derived from the full set of 1423 individuals") are not printed, so the
equations cannot be evaluated, and a module may not invent them. The webtool computes skin server-side
and publishes no parameters. RM567 tracked it until the person dropped the skin model on 2026-12-19 (D21); RM587 formalizes Hart et al. 2013's rule-based predictor instead.

## The counted allele, and the strand

The workbook names each variant's **minor allele**, some on the reverse strand (its `rs12913832_T` is
the forward `A`). Every counted allele here was taken to the forward strand and checked twice:

1. against `aHISplex`'s published per-variant strand table (`trans_GRCh38.tsv`, GPL-3.0), which states
   F or R per variant;
2. against gnomAD v4 non-Finnish-European frequencies from Ensembl: the forward allele chosen is the
   minor one at all 23 SNPs, which is what the workbook says it counts.

The two agree at all 24 variants. `rs312262906` (MC1R N29insA) is an insertion, so it states
`ref=C`, `alts=CA` and `effect_allele=CA` as 0.12 requires of an indel term.

## Checked against the authors' own predictions

The transcription was checked by reproducing published probabilities, never by a second
implementation of the model:

- **The workbook's own all-zero genotype**: all three models reproduce its printed probabilities to
  twelve decimals (eye 0.858155 / 0.080703 / 0.061142; hair 0.742506 / 0.217572 / 0.001905 / 0.038017;
  shade 0.949152 / 0.050848).
- **Walsh 2014's 119-person test set** (Supplementary Table 4): for 118 of 119 people some genotype
  of the six eye variants reproduces all three printed probabilities to within 1e-5. The 119th is off
  by 1.1e-5, which is the supplement's own rounding.
- **Chaitanya 2018's 19 casework samples** (Supplementary Table 2 of PMID 29753263): all 19 eye
  predictions are reproduced exactly (worst gap 1.7e-16), and all 19 hair predictions are reproduced
  exactly by some genotype of the 22 hair variants (worst log-odds gap 4.4e-14).

A reproduction is evidence the numbers are right, not that any particular person's genotype was
recovered: the search finds *a* genotype giving those probabilities.

## Licensing

The coefficients are facts from a paywalled Elsevier article whose supplement the publisher serves
openly. The paper states no licence, so its row in `licensing.csv` leaves the terms empty and the compile gate
warns rather than gating (`@no-named-licence`). Cite PMID 24528593. Nothing from the Erasmus MC
webtool or its manual is used: that manual reserves all rights, and its models are refits on a larger
database than any publication describes.
