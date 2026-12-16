# Simultaneous state splitting and decoding-window certification

**Author:** Naghmeh Akhavan, Department of Mathematics, University of Michigan, Ann Arbor, MI, USA  
**ORCID:** [0000-0002-9474-4486](https://orcid.org/0000-0002-9474-4486)

This repository contains the code and data for the paper

> Naghmeh Akhavan, *Simultaneous state splitting and decoding-window certification for
> constrained coding, with applications to DNA data storage*, manuscript, 2026.

It constructs finite-state encoders for constrained channels (run-length-limited
constraints and DNA-storage constraints). It also certifies their properties exactly and
reproduces every table and the comparison figure of the paper.

## What the code does

A labeled graph is stored through its symbolic matrix $A=\sum_a aA_a$, one nonnegative
integral coefficient matrix $A_a$ per output label.

1. **Construction.** The Adler–Coppersmith–Hassner state-splitting algorithm is written as a sequence of
   *simultaneous* splittings $A_a = SR_a$, $B_a = R_aS$, using one division matrix $S$ for
   all labels. Every splitting round is checked in this form.
2. **Exact certification.** The code certifies every encoder exactly; none of the checks below is a simulation.
   - **Shape:** each output block has length $q$, each state has exactly $2^p$ out-edges, and the input tags at each state are distinct.
   - **Constraint:** every output sequence satisfies the constraint, checked with a subset-construction test.
   - **Losslessness and windows:** the label-pair matrix $P_A=\sum_a A_a\otimes A_a$ gives the right-closing delay, which implies losslessness. It also gives every sliding-block decoding window $(m,\alpha)$, for the edges and for the input tags.
3. **Lower bounds.** The code computes two lower bounds on the number of encoder states:
   - an exact test for one-state encoders (block codes), computed as a maximum-weight clique;
   - the Marcus–Roth bound.
4. **Optimization.** A seeded randomized search reduces the number of states and the length of the decoding window. It combines deterministic and random splittings, merging and a tag-assignment search.
5. **Decoding.** A sliding-block decoder works directly on the encoder graph, without a lookup table. It outputs an erasure whenever the tag is not unique.

## Requirements

- Python 3.11 or later
- `numpy` 1.24 or later
- `networkx` 3.0 or later

```
git clone https://github.com/Naghmeh-Akhavan/simultaneous_state_splitting.git
cd simultaneous_state_splitting
pip install -r requirements.txt
```

Tested on Windows 11 with Python 3.14.5, numpy 2.4.6 and networkx 3.7, and with Python 3.11,
numpy 1.24 and networkx 3.0.

## Usage

Run all commands from the repository root. `python code/ss_encoder.py --help` describes them.

| Command | What it does | Time |
|---|---|---|
| `python code/ss_encoder.py tables` | Builds, optimizes and certifies all encoders. Writes the tables to `tables/`, the comparison figure to `tables/comparison.tex` and all transition tables to `encoders/`. | about 1 minute |
| `python code/ss_encoder.py study tables` | Runs the robustness study over the seeds 0–9 and the ablation study, writing `tables/seeds.tex` and `tables/ablation.tex`. Runs in parallel processes. | several minutes |
| `python code/ss_encoder.py figure` | Regenerates the comparison figure from the files in `encoders/`, certifying each encoder again first. | seconds |
| `python code/ss_encoder.py timing` | Certifies every exported encoder again and measures the decoding time per block (median of five runs). | under a minute |

The random seeds are fixed: 2026 for the search, 1 for the simulations and 0–9 for the
seed study. In both tested configurations, the `tables` command regenerated its five files in
`tables/` and all files in `encoders/` without any difference. The running times in
`tables/seeds.tex` and the decoding times depend on the machine.

## Repository contents

```
code/ss_encoder.py   the complete implementation (a single module)
encoders/            transition tables of all 30 encoders reported in the paper
tables/              LaTeX tables and the TikZ comparison figure used in the paper
```

The following table maps the paper's tables and figure to the files that produce them.

| In the paper | File |
|---|---|
| Table 2 (baseline encoders) | `tables/results.tex` |
| Table 3 (optimized encoders) | `tables/optimized.tex` |
| Table 4 (comparison with published RLL encoders) | `tables/literature.tex` |
| Table 5 (lower bounds) | `tables/lowerbound.tex` |
| Table 6 (seed study) | `tables/seeds.tex` |
| Table 7 (ablation study) | `tables/ablation.tex` |
| Figure 7 (baseline vs optimized) | `tables/comparison.tex` |
| Golden mean worked example (Section 7.4) | `encoders/golden_mean_rate2-3_baseline.txt` |

### Encoder files

Each constraint and rate has three encoder files: `<constraint>_rate<p>-<q>_baseline.txt`,
`..._fewest_states.txt` and `..._shortest_window.txt`. Each file is a tab-separated
transition table. The header lines start with `#` and give the number of states, the
right-closing delay and the tag-decoding window $(m,\alpha)$. Every other line describes one
edge:

```
state   input tag (p bits)   output block (q symbols)   next state
```

For example, the eight-state rate 7:4 DNA encoder (homopolymer runs of length at most 2,
local GC content) is `encoders/dna_rle_2_gc_rate7-4_fewest_states.txt`. It has 1024
edges, 128 for each state. You can load any encoder with `load_encoder(path, 2**p)` from
`code/ss_encoder.py`.

### Constraints

| Name in files | Constraint |
|---|---|
| `rll_d_k` | binary $(d,k)$ run-length-limited constraint |
| `golden_mean` | binary sequences without `11`, the $(1,\infty)$ RLL constraint |
| `dna_rle_r` | DNA sequences over {A, C, G, T} with no homopolymer run longer than $r$ |
| `dna_rle_r_gc` | the same, and in addition every window of 4 consecutive bases contains 1 to 3 bases from {G, C} |

## Citation

If you use this code, please cite the paper. The entry will be updated with the journal
reference once the paper is published.

```bibtex
@unpublished{akhavan_simultaneous_state_splitting,
  author  = {Akhavan, Naghmeh},
  title   = {Simultaneous state splitting and decoding-window certification for
             constrained coding, with applications to {DNA} data storage},
  note    = {Manuscript. Code: \url{https://github.com/Naghmeh-Akhavan/simultaneous_state_splitting}},
  year    = {2026}
}
```

## License

The code and data are released under the MIT License; see [LICENSE](LICENSE).

## Contact

Naghmeh Akhavan, nakhavan@umich.edu, ORCID [0000-0002-9474-4486](https://orcid.org/0000-0002-9474-4486)
