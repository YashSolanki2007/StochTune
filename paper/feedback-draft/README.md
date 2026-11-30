# StochTune feedback manuscript

**Numerical Sampling and Corpus-Level Lexical Calibration in Language Models**

Yash Solanki, University of Washington. November 28, 2026.

This separate, informal manuscript covers numerical probability-mass sampling,
Shakespeare unigram/bigram matching, and the completed Emma continuation studies.
It preserves the relevant comparisons, uncertainty and limitations within those
studies. The earlier, broader report in the parent directory remains intact.
This draft has not been submitted to a venue or arXiv.

Read the [compiled PDF](stochtune-feedback-draft.pdf) or download the
[standalone LaTeX bundle](stochtune-feedback-latex.zip). The draft covers
completed results through job 535088; the newly submitted matched control is
not included because its results were not available when the draft was written.

## Compile

Run `bash build.sh` from this directory. Tectonic is preferred; latexmk is the
fallback. The output is `stochtune-feedback-draft.pdf`. The standalone source
bundle includes figures, tables, the bibliography and a compiled bibliography
file. Upload its contents to Overleaf and select `main.tex`, using pdfLaTeX.
Compilation requires no model weights, experiment data, credentials, shell
escape or special conference class.

## Regenerate the analysis assets

From a full repository checkout with the analysis dependencies installed:

```bash
python paper/feedback-draft/generate_assets.py
```

This reads committed results and produces five vector figures, six table
fragments, `selected-results.json` and SHA-256 provenance in
`source-records.json`. Regeneration requires the full checkout; ordinary LaTeX
compilation uses the included assets. No training, cluster job, remote upload
or W&B run is started by either script.

Main records are in `results/sft-v1`, `results/rl-v1`,
`results/passage-rl-v1/ddp`, `results/passage-unigram-v1`, and `results/emma-v1`.
Emma jobs 524624, 530088 and 535088 correspond to E1, E2 and E3. Values are
reported from the achieved final checkpoints. Numerical intervals and
prompt-level comparisons condition on saved generations from one training
seed; they do not measure retraining variability.

The manuscript separates raw corpus KL from count-matched sensitivity checks,
and model-judge scores from independent human quality assessments. E3 changes
both the distribution weight and training schedule. None of the results is
presented as proof of exact random sampling, convergence or optimal weights.
