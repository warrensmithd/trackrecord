# Working on trackrecord

- Code decides which vessel-days are anomalous. A model may explain flags; it may never add or drop a vessel,
  change a number, or say a vessel is spoofing or name a motive. Describe behavior as "consistent with".
- Detector thresholds in `trackrecord/detect.py` are frozen for the real run. Change them only against
  development-half vessels or synthetic data, and say so in the commit message.
- Detectors must never read the spike ledger.
- Never commit real vessel IDs, names or `data/private/`. Published outputs use codes like V-0147.
- Never commit `.env` or API keys. Run `pytest -q` before every commit.
- Professional writing in this repo uses no em dashes, and never calls a spiked sample a "trap".
