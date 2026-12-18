# trackrecord

**Models are rented. History is owned.**

A working prototype for one claim: when you are trying to tell whether a ship is
faking its position, a vessel's own history matters more than which model you use.
The same four detectors run unchanged with no history, 1 week, 1 month, 3 months
and 11 months of history behind them. We measure what each depth catches and how
many false alarms it raises.

Part of a series on AI in supply chain software. Earlier prototypes:
[ruleclock](https://github.com/warrensmithd/ruleclock),
[fineprint](https://github.com/warrensmithd/fineprint),
[whereused](https://github.com/warrensmithd/whereused).

## What it does

1. **Ingest.** NOAA's public 2024 AIS ship positions, cut down to Houston–Galveston
   (or a synthetic stand-in with the same columns).
2. **Spike.** Five kinds of fake behavior are injected into a 4-week test window
   (Dec 2–29), on held-out vessels only, with a separate answer ledger.
3. **Baseline.** Each vessel gets a profile built only from history before the window:
   top speed, usual reporting gaps, the 5 km squares it has visited, and what it
   normally claims to be. Too little history means a generic profile for its type.
4. **Detect.** Four fixed rules: impossible track, dark gap, identity clash, pattern break.
5. **Evaluate.** Spikes caught by type, false alarms per 100 clean vessel-days, precision.

| Spiked sample | What is faked | Needs history? |
| --- | --- | --- |
| Position jump | Reports a position 3–150 km away for 20–90 minutes | Partly |
| Dark gap | Goes silent for 6–30 hours while underway | For false alarms |
| Cloned identity | A second track broadcasts the same ID elsewhere | No: this is the control |
| Identity swap | Claims a different length and type for a day | Yes |
| Fabricated loiter | Real track replaced by a plausible one somewhere it has never been | Yes |

## Results on real ships

NOAA's 2024 AIS positions for Houston–Galveston: 35.3 million positions, 5,619 vessels.
Test window Dec 2–29, test-half vessels only, 5 seeds x 40 spiked samples per depth.
Thresholds frozen in commit `30b558c` before the test half was scored; scored once at `d64e32c`.
See `bench/depth-noaa-test.json`. Percentages are of 200 spiked samples per depth, rounded half up.

| History | Spikes caught | False alarms per 100 clean vessel-days | Precision |
| --- | --- | --- | --- |
| None (generic profile) | 63% | 0.9 | 0.27 |
| 1 week | 76% | 3.2 | 0.12 |
| 1 month | 84% | 1.6 | 0.23 |
| 3 months | 90% | 0.9 | 0.35 |
| 11 months | 91% | 0.8 | 0.39 |

| Spiked sample | None | 1 week | 11 months |
| --- | --- | --- | --- |
| Position jump | 80% | 82% | 88% |
| Dark gap | 100% | 100% | 100% |
| Cloned identity (control) | 100% | 100% | 100% |
| Identity swap | 0% | 35% | 93% |
| Fabricated loiter | 33% | 60% | 73% |

What it shows:

- Almost a year of history catches 91% of spiked samples against 63% with none, at no
  more false alarms (0.8 vs 0.9 per 100 clean vessel-days, about 6 alerts a day across the port).
- A little history is worse than none: one week triples the false alarms.
- With history, dark-gap false alarms fall by more than half (398 to 174 vessel-days),
  because each ship is judged against its own reporting rhythm.
- The control, cloned identity, is caught 100% at every depth.

How we got there, including the misses: the first development run flagged ships for passing
through squares they had never crossed (5,211 of 5,390 false-alarm days). The pattern-break
rule was changed to count only stops where neither the ship nor the fleet normally stops.
The fleet threshold was then chosen on development vessels (`bench/tune.py`): catch as much
as possible without more false alarms than the no-history baseline. That criterion was stated
after seeing the sweep, and the commit says so. On development vessels 11 months halved false
alarms; on test vessels it only matched them. We report the test result.

## Results on synthetic data

`python -m trackrecord.experiment --half test` (5 seeds). See `bench/depth-synth.json`. These
come from a generator written alongside the detectors, so they show the method runs, not that
the claim is true.

## Ask it questions

Code decides which vessels are flagged. A model answers the analyst's question in plain
English, and a gate reads the answer back: every flagged vessel listed, no vessel added,
every number and time copied from code's facts, no claim of intent ("consistent with
spoofing" is allowed, "is spoofing" is not), and the history depth stated. One repair,
then code's own words.

```bash
python -m trackrecord.cases                           # bench/cases-synth.json: flags at 11 months of history
TRACKRECORD_PROVIDER=anthropic python bench/run.py    # 4 questions x 3 runs through the gate
TRACKRECORD_PROVIDER=anthropic python bench/history_test.py --days 60
```

`history_test.py` asks whether the model needs history too: it judges 60 vessel-days
from their raw positions, once with no context and once with the vessel's 11-month profile.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m trackrecord.synth                 # writes data/synth-2024.parquet (~6 s)
python -m trackrecord.experiment            # history-depth experiment (~15 s)
pytest -q
```

## Run it on real NOAA data

The fetch reads each 2024 daily file remotely (up to ~325 MB each, so tens of GB of
transfer for a year) and saves only the Houston slice. Run it overnight. It skips days
already done, so you can stop and restart it.

```bash
python -m trackrecord.ingest fetch --start 2024-01-01 --end 2024-12-31 --workers 4
python -m trackrecord.ingest combine        # writes data/houston-2024.parquet, codes like V-0147
python -m trackrecord.experiment --data data/houston-2024.parquet --half dev --out bench/depth-noaa-dev.json
# only after the thresholds are frozen and committed, once:
python -m trackrecord.experiment --data data/houston-2024.parquet --half test --out bench/depth-noaa-test.json
```

`combine` replaces every real vessel ID with a code. The mapping stays in
`data/private/`, which git ignores. No real vessel is named in anything this repo publishes.

Data: NOAA Office for Coastal Management, Nationwide Automatic Identification System 2024,
CC0 1.0. NOAA notes these files had extra cleaning to remove anomalies, so natural
false alarms will be lower than in a raw feed.

## Keeping it honest

- Thresholds are fixed in `trackrecord/detect.py` before the real data is scored; the
  commit hash is written into every results file.
- Vessels are split 50/50 by a hash of their ID. Spikes and reported numbers use the test half only.
- Detectors read positions only. Only the evaluator reads the ledger.
- Cloned identity needs no history, so its catch rate should not change with depth.
  A test enforces that on synthetic data.

## License

Code: MIT. See [LICENSE](LICENSE). The NOAA AIS data is public domain (CC0); real vessel IDs are never committed.
