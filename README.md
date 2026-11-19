# Delayed labels and adaptive conformal inference

Code for the paper "Delayed Labels Can Destabilize Adaptive Conformal Prediction". It runs
adaptive conformal inference (ACI) and its variants on data streams whose labels arrive D steps
late, and evaluates DA-ACI, which caps the step size at alpha / ((1 - alpha)(D + 1)).

## What is here

| Path | Purpose |
| --- | --- |
| `code/methods.py` | ACI with a shared state under delay, interleaved ACI, the step-size caps, and the coverage metrics. |
| `code/streams.py` | The data streams: Elec2, Bike, California Housing and NSW demand forecasting (downloaded through scikit-learn), plus the synthetic streams. |
| `code/run_short.py` | All experiments. The protocol is described at the top of the file. Writes `results/short/*.json`. |
| `code/make_short.py` | Builds every table and the sweep figures from `results/short/` into `out/`. |
| `results/short/` | Saved results, so tables and figures can be rebuilt without rerunning the experiments. |
| `extra_figures/` | Scripts for Figure 1 (from `hero_data.npz`), the onset figure and the delay schematic. |

## Setup

```bash
python -m pip install -r requirements.txt
```

## Rebuild tables and figures from the saved results

```bash
cd code
python make_short.py
cd ../extra_figures
python make_hero.py
python make_onset_figure.py ../code
python make_delay_schematic.py
```

## Rerun the experiments

```bash
cd code
python run_short.py
python make_short.py
```

The real data sets are downloaded on first use. On Windows, set `SCIKIT_LEARN_DATA` to a short
path if the download fails with a path-length error.
