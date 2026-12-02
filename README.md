# Beyond the Tags: How Stored History Shapes Resistance and Influence in a Model Tissue

Two groups of cells can carry identical tags and show identical current behaviour while holding different internal memory states, because of how they formed. This computational study asks how the way that memory is stored affects two different things: **how hard a group is to change**, and **how well it changes the tissue around it**.

The project began from a transplant question: is anything linking cells to the system they formed in, beyond HLA tags? The results are about modelled states in a lattice tissue, not about real grafts. They are hypotheses to test, not conclusions.

![Same tags, different history](figures/fig3_same_tags.png)

## Key findings

- **Same visible state, different memory, different outcome.** Grafts matched on tags and current behaviour, differing only in history, were absorbed up to about 35% more slowly when they carried more consolidation (897 vs 665 steps, n = 20 each). Stable time built that memory; a long but turbulent history did not.
- **Only the losing side's memory matters.** An old graft resisted absorption about 35% longer but took over no faster. An old host resisted takeover about 40% longer but absorbed no faster. This held in four independent setups and six sensitivity variations, and the host result was predicted in writing before it was run.
- **Why, for rate-type memory:** when memory only scales how fast cells change, a simple front-speed estimate (time ∝ 1 + c of the losing side) matched frozen-memory runs within 2%.
- **Landscape-type memory changes the answer.** When memory instead deepens a cell's own preferred state (chromatin-style marks), protection is much stronger, and history also gave a modest converting advantage (takeover up to 17% faster, n = 60).
- **Delivery timing:** graft pieces delivered close together in time support each other; pieces delivered far apart are each absorbed as if alone.

**Limits:** in the main model, consolidated cells change more slowly by construction, so resistance itself is an assumption. The finding is how it plays out in a coupled tissue. All parameters are illustrative.

## The model

Each cell on an L × L periodic grid (default 20 × 20) has a reading style `r` in a double-well landscape with a host style (0.7) and a graft style (1.3), neighbour coupling and noise. A consolidation variable `c` grows while a cell stays near its own recent average and slows its changes by `1 / (1 + c)`. Nothing in the rules refers to age: "old" groups simply developed longer. The full equations and parameters are in the report.

## Running it

Requires Python 3 with:

```
pip install numpy matplotlib
```

The main reproduction script runs one section at a time, or everything:

```
python beyond_the_tags_sim.py mirror
python beyond_the_tags_sim.py all
```

Sections: `mirror`, `map`, `timing`, `staged`, `replication`, `sensitivity`, `sametags`, `theory`, `chromatin`, `all`. Random seeds are fixed, so results reproduce exactly.

## Files

| File | What it is |
| --- | --- |
| `beyond_the_tags_sim.py` | Main model and every reported experiment (clean reproduction script) |
| `hidden_memory_swap.py` | Does the *hidden* memory cause the age effect? (builds on the main script) |
| `swap_checks.py` | Checks for `hidden_memory_swap.py` |
| `tissue_memory_model.py` | Resistance and influence in a model tissue (builds on the main script) |
| `make_figures.py` | Figures for the tissue study; reads `main_results.pkl` and `matched_results.pkl` from `tissue_memory_model.py` |
| `shared_reading_model.py` | Earlier version: experience-dependent reading with a shared signal-to-fate model |
| `study1_matched.py` | Study 1: what a single cell remembers, and for how long |
| `figures/` | Main result figures |
| `Beyond the Tags.pdf` | Full report, including the original design, written before any simulation, and the lab notebook (versions 1–13) |

## Notes

Every result was checked by rerunning it.

Author: Abri Kruger
