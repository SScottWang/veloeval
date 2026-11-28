# Independent Ground-Truth Metrics

The direction, coherence and temporal metrics are all scored against structure
that was itself read off the transcriptome. A systematic error shared across the
field is invisible to them by construction.

The metrics here use a signal the model never saw:

- {func}`~veloeval.metrics.phase_dir` — FUCCI fluorescence, a protein-level,
  live-imageable readout of cell-cycle position
- {func}`~veloeval.metrics.phase_turn` — the same phase, keeping only how the
  velocity turns round the cycle
- {func}`~veloeval.metrics.truth_cos` — metabolic labelling, a physical clock
  with real units
- {func}`~veloeval.metrics.gamma_corr` — labelling-derived degradation rates,
  compared gene by gene
- {func}`~veloeval.metrics.lineage_fate` — clonal barcodes: where a
  progenitor's sisters ended up
- {func}`~veloeval.metrics.rate_err` — live imaging: how long one cell cycle
  takes, in hours

They are the point of the benchmark, and they have the narrowest applicability
of anything here: they need FUCCI reporters, a labelling channel, clonal
barcodes or a measured cycle length, and
`truth_cos` and `gamma_corr` need gene-wise correspondence, so methods whose
velocity lives in a learned latent space return `not_applicable` rather than an
incomparable number. **Read the `not_applicable` details, not just the values.**

```{eval-rst}
.. autosummary::
   :toctree: generated

   veloeval.metrics.phase_dir
   veloeval.metrics.phase_turn
   veloeval.metrics.truth_cos
   veloeval.metrics.gamma_corr
   veloeval.metrics.lineage_fate
   veloeval.metrics.rate_err
```

```{rubric} Turning round the cycle
```

{func}`~veloeval.metrics.phase_dir` reads the velocity in an embedding, where a
field with no local information can score well, as one does on
{func}`~veloeval.metrics.cbdir`: the projection through the neighbour graph
turns any velocity along the data. {func}`~veloeval.metrics.phase_turn` is
{func}`~veloeval.metrics.cbturn` on the cycle. The FUCCI phase is cut into 8
equal-width bins, each bin to the next is one edge — the last back to the
first — and the score is how far the mean boundary velocity of each edge turns
with the edge's direction in gene space, beyond the mean over edges. Every
constant field scores 0 and a reversed one the negative.

```python
ve.prepare(adata, reference=ref)
M.phase_turn(adata, ref, phase_key="fucci_phase")
```

On RPE1 FUCCI (dynamo's scEU-seq, 2793 cells) and U2OS FUCCI (RegVelo's
processed file, 1146 cells), scvelo 0.3.4:

| velocity | RPE1 `phase_dir` (UMAP) | RPE1 `phase_turn` | U2OS `phase_dir` (UMAP) | U2OS `phase_turn` |
| --- | --- | --- | --- | --- |
| scVelo dynamical | 0.314 | 0.161 | 0.414 | 0.151 |
| scVelo deterministic | 0.503 | 0.016 | 0.448 | 0.129 |
| constant, G1 to S/G2M | 0.347 | 0.000 | 0.329 | 0.000 |
| shuffled across cells | −0.070 | 0.004 | −0.003 | 0.007 |
| shuffled q97.5 (dynamical) | | 0.010 | | 0.015 |

A constant field scores above scVelo's dynamical model on RPE1 in the UMAP, and
random constant directions span −0.34 to 0.33 on U2OS; on `phase_turn` they
all score 0. scVelo's deterministic model ranks first on RPE1 by `phase_dir`
and barely turns. From 6 to 16 bins, equal-width or equal-count, the values
move by about 0.03 and the order of methods holds. Read `phase_dir` in the
UMAP next to a constant and a shuffled field.

```{rubric} The labelling reference
```

veloeval compares against a reference; it does not build one. Derive it from
the labelling channel with a tool such as dynamo, on the same cells, and hide
that channel from the method being scored. How depends on the design:

- **one-shot** — a single labelling pulse of length $t$. Only under steady state
  does the new/total fraction give the rate, $k = 1 - e^{-\gamma t}$, so fit $k$
  on unperturbed cells; stimulated or differentiating cells read a rise in
  transcription as fast decay. The reference velocity is then
  $\gamma\,(N/k - R)$ for new RNA $N$ and total RNA $R$.
- **kinetics (pulse)** — several labelling lengths; the accumulation of new RNA
  fits $\alpha$ and $\gamma$ without assuming steady state.
- **pulse-chase (degradation)** — labelled RNA decays as $e^{-\gamma t}$ once
  labelling stops, giving $\gamma$ directly.

`gamma_corr` needs a trustworthy $\gamma$; `truth_cos` also needs cells that are
changing, since at steady state the reference velocity is close to 0
everywhere and the cosine is noise.

| Design | `gamma_corr` | `truth_cos` |
| --- | --- | --- |
| one-shot, every cell at steady state | yes | no — nothing is changing |
| one-shot, cells differentiating, no unperturbed group | with caution — $\gamma$ biased | with caution |
| one-shot + perturbation time course with an unperturbed group | yes — fit on that group | yes |
| kinetics (pulse) | yes | yes |
| pulse-chase, chase only | yes | no — transcription unseen |
| pulse and chase together | yes | yes |
| no labelling | no | no |

Labelled and spliced reads must come from the same cells, and incomplete 4sU
conversion lowers the new/total fraction and so $\gamma$ unless corrected.

Values are low on real data and need controls beside them: a cell-shuffled
velocity keeps each gene's average direction and scores above 0. When
comparing methods, pass them all the same `genes`: a method that leaves
poorly fitted genes `nan` is otherwise scored only on the genes it fits well.
For `gamma_corr`, splicing models fix rates only up to each gene's time scale,
so pass a ratio such as scVelo's `fit_gamma / fit_beta`.
