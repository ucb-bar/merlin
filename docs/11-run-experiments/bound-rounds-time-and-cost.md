# Bound rounds, time and cost

The **`budget`** section of a run says when authoring stops. After this page you can bound a run by rounds, by time or by tokens, and say what happens when an author stops making progress.

## The limits

```yaml
budget: {max_rounds: null, max_wall_s: 7200, round_timeout_s: 900, stagnation_rounds: 5}
```

| Key | Default | Meaning |
|---|---|---|
| `max_rounds` | 5 | Rounds of authoring. `null` leaves time as the only bound and needs a positive `max_wall_s` |
| `max_wall_s` | none | Seconds of the author's turns, added up over the run |
| `round_timeout_s` | 1800 | Seconds for one turn of the author |
| `max_total_tokens` | none | Tokens over all turns, checked between turns |
| `max_cost_usd` | none | Estimated cost. Needs a `price` section in USD per million tokens |
| `stagnation_rounds` | none | Rounds without progress before a checkpoint, at least 3 |

A study file sets `authoring_seconds` instead, and its protocol turns that into the deadlines of every stage ([Write and launch a study](write-and-launch-a-study.md)). That deadline also covers the time an author waits, whereas `max_wall_s` counts only the time its turns take.

## An author without progress

With `stagnation_rounds: 5`, two decisions in a row that are blocked, or two snapshots in a row that are identical, add a "Change strategy" section to the next brief. It asks for a new **hypothesis** and a test on a public counterexample.

Five identical snapshots, or five blocked decisions without progress, stop the author with the reason `stagnated`. In a stage with [early tuning](start-tuning-before-all-checks-pass.md), rounds that repeat the same failing checks count as well, even when each edit changes the source. Grades that are still pending are collected before the run hands its compiler on.

Next: [Run a compiler through stages](run-a-compiler-through-stages.md)
