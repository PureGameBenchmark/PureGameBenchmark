# Fixed 8×8 Board and Whole-Slide Step Counting for Rush Hour

Unlike classic 6×6 Rush Hour and `EnvCommons/rush_hour`'s single-cell `+/-` step interface, `rush_hour` (`game21`) uses a fixed **8×8** board across all three tiers (`easy`, `medium`, `hard`) and counts each unobstructed multi-cell vehicle slide (`steps >= 1`) as **1 step**.

## Considered Options

- **Classic 6×6 across all tiers**: Rejected because modern frontier reasoning models saturate short 6×6 layouts quickly, and `klotski` (`game5`) already covers compact 5×4 sliding-block search.
- **Variable board sizes (6×6 / 7×7 / 8×8) or single-cell step counting**: Rejected because keeping a uniform 8×8 geometry ensures clean monotonic BFS tier separation (`14–22` / `25–38` / `42–70` slides), and counting whole slides prevents long empty-lane shifts on 8×8 from inflating step counts and distorting search-depth difficulty metrics.

## Consequences

- Starting difficulty (`easy`: 10–13 vehicles, 14–22 optimal slides) is materially higher than standard 6×6 benchmarks, providing stronger head-to-head differentiation.
- Step counting deliberately differs from `klotski` (where `steps=k` consumes `k` steps); prompts and tool schemas must state `1 slide = 1 step` explicitly.
