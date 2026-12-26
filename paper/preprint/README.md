# StochTune preprint

**Distribution Matching in Language Models: Numerical Sampling and Lexical Control**

Yash Solanki, University of Washington. Prepared December 26, 2026.

[Read the PDF](stochtune-preprint.pdf) ·
[Download the self-contained LaTeX archive](stochtune-arxiv-source.zip)

This 12-page manuscript covers numerical sampling, word-level Shakespeare and
the four completed main Emma configurations, including the matched 1,000-step
coefficient comparison. The revised presentation follows a research-paper
structure: motivation and related work, method, experimental setup, results,
discussion, conclusion, and supporting appendices. It contains three figures,
seven tables and sixteen references. The repository link is a first-page
footnote. Model hashes, job identifiers and file paths are retained in repository
records rather than the manuscript. No submission to arXiv has been made.

## Build and source archive

Run `bash build.sh` in this directory, using Tectonic or latexmk. The source
archive contains `main.tex`, `references.bib`, compiled `main.bbl`, all vector
figures and included table fragments. Select `main.tex` with pdfLaTeX when
uploading to arXiv or Overleaf. No custom class, network access, model weights,
shell escape or experiment data are needed to compile the archive.

The source archive contains only the figures and table fragments used by the
manuscript, together with TeX and bibliography inputs. The
analysis program and provenance records remain available here in the repository.
It follows arXiv's [TeX submission guidance](https://info.arxiv.org/help/submit_tex.html).

## Regenerate the recorded-sample analysis

With the repository's analysis dependencies:

```bash
python paper/preprint/generate_assets.py
```

The generator reconstructs word counts independently, checks KL/JSD, score and
length summaries against recorded metrics, and verifies identical base passages
across Emma arms. It creates four vector figures (three used in the manuscript),
seven table fragments (five included directly) and
`analysis/results.json`; `analysis/source-records.json` hashes all inputs.
The compact target is archived in `analysis/emma-target.json`; regeneration
uses the original prepared vocabulary when available, otherwise that exact
archived PMF. No new corpus download or model generation is needed. The target
comes from the original training continuations and excludes held-out answers.

Text diagnostics use seed 20261226: 2,000 count subsamples and 10,000 paired
prompt bootstrap resamples. These are new CPU analyses of existing samples,
not new model experiments. Earlier count-matched numbers differ slightly
because the previous reports used other Monte Carlo seeds/resample counts.
Numerical bootstrap statistics remain the original archived analysis, seed 90210.

## Final author review and submission metadata

`submission-metadata.txt` provides the title, author, plain-text abstract and
suggested categories to copy into a submission form. Confirm author/affiliation,
all claims, and the license you choose in that form. An arXiv account and category
[endorsement](https://info.arxiv.org/help/endorsement.html) may be required.
See the [license choices](https://info.arxiv.org/help/license/index.html).
Compilation readiness does not guarantee moderation acceptance or peer review.

The paper reports one training seed per configuration, a repeatedly inspected
test panel and model-based quality evaluation. Those material limits remain
in the manuscript. This work has no claimed venue acceptance, arXiv identifier,
or unperformed human evaluation.
