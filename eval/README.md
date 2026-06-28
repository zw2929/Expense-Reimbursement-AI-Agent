# Evaluation harness

Measures how good the extraction agent actually is — against a hand-labeled
golden set, not vibes.

## Quick start (no API key needed)

```bash
python eval/run_eval.py --demo
```

This scores the bundled `examples/predictions.example.json` against
`examples/golden.example.json` and prints:

- **Item precision / recall / F1** — did we find the right *number* of expense
  items (missed items, hallucinated items)?
- **Per-field accuracy** — of the items we matched, how often is the amount,
  date, and each category correct?
- **Review-routing effectiveness** — the metric that matters for a review tool:
  - *wrong-caught recall*: of the predictions that were actually wrong, how many
    did `needs_review` flag for a human?
  - *review-queue precision*: of everything we flagged, how much was really wrong?

## Scoring your own model

1. Build a golden file by hand-labeling a sample of receipts (same JSON shape as
   `examples/golden.example.json`).
2. Produce predictions in the same shape. The CLI can dump these for you:
   ```bash
   python main.py --folder ./receipts --debug-dir ./debug_out
   ```
   (each `page_*_records.json` carries `confidence`, `needs_review`, `risk_flags`)
   then collate them into one `{filename: [items]}` file.
3. Run:
   ```bash
   python eval/run_eval.py --golden eval/golden.json --predictions preds.json
   ```

## Use in CI

Gate a pull request on a minimum accuracy:

```bash
python eval/run_eval.py --demo --min-accuracy 0.7   # exits non-zero if below
```

## Why these metrics

In a trust & safety / risk setting, a *silently wrong* extraction is worse than
an obviously missing one. The routing metrics make the safety property explicit:
they quantify how much of the model's error the human-review queue actually
catches, so prompt/model changes can be judged on **safety**, not just accuracy.
