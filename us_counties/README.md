# US counties

One run per county (10 km margin), merged into its state.

| Step | Command |
|---|---|
| 1. Boundaries | `python boundaries.py` |
| 2. Feeds | `python consolidate_feeds.py`, `python feed_bboxes.py` |
| 3. Counties | `python run_counties.py "Rhode Island"` (finished counties are skipped) |
| 4. States | `python merge_state.py`, or `python merge_ready.py` for every finished state |

`run_all_states.py` runs whole states instead.

`additional_data/` (required, not in the repository): hand-checked lists of feeds to replace, add or skip.
