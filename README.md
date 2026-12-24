# Global Melt and Flood Visual System

An interactive global map of large rock and ice avalanches that can develop into floods. It shows estimated failure rates, simulated runout, and projections to 2100.

**Live site:** https://connoryqueen.github.io/global-melt-flood-visual-system/

**Methods and evidence:** https://connoryqueen.github.io/global-melt-flood-visual-system/methods.html

This is a research and screening tool. It should not be used for site selection, engineering design or evacuation decisions.

## Contents

- Global map of modeled failure rate and downstream exposure at 0.1° resolution.
- Dashboards for 72 locations. A dashboard loads when the globe is zoomed in on a location, or from a link such as `#loc=blatten-birch-glacier&y=2050&s=ssp245&b=30`.
- Projections from 2025 to 2100 under three emissions scenarios, including glacier area and estimated rock temperature.
- A simulated failure for each location, covering slope acceleration, avalanche and flood.
- An example of the inverse velocity method using data from Blatten, Switzerland, in 2025.

## Model summary

1. **Slope stability.** Rock temperature (Boeckli et al. 2012), heat conduction to 15 m depth and the strength of ice-filled joints (Mamot et al. 2018) are used to estimate the proportion of steep terrain with weakened joints, at present and with 1 to 5 °C of additional warming.
2. **Regression.** A Bayesian multilevel model relates terrain, ice, fault, earthquake, rock type and climate variables to recorded failures. Grid cells are nested within 27 mountain ranges and regions.
3. **Failure rates.** Rates are scaled to the 70 failures of at least 1 million m³ recorded from 2000 to 2025.
4. **Runout.** A Voellmy model is applied along the valley below each location, with friction calibrated on 31 events.
5. **Projections.** OGGM glacier projections and IPCC AR6 warming levels are combined with a range of assumptions about how failure rates respond to rock warming and glacier loss.

## Performance

Scores are areas under the ROC curve with entire mountain ranges held out.

| Test | Full model | Without climate terms | Local relief only |
|---|---|---|---|
| Glacier terrain, all regions | 0.86 | 0.87 | 0.82 |
| Within mountain ranges | 0.86 | 0.86 | 0.78 |
| Rock and rock-ice failures, within ranges | 0.89 | 0.90 | 0.87 |
| All modeled terrain | 0.92 | 0.93 | 0.88 |

When fitted to failures recorded up to 2012, the model placed 92% of the 39 additional cells with later failures in the highest-ranked 10% of terrain, compared with 69% for local relief. Removing the climate terms did not lower performance, so these results do not show that warming improves the prediction of failure locations.

In leave-one-out testing on 31 events, the 80% runout interval contained the observed distance for 81% of events. In a simulation of the 2026 Langtang event with a volume of 100 million m³, 24% of runs reached the border crossing at 20.6 km, which the actual event passed.

## Revision notes

- The 1.62 °C residual error of the rock temperature equation is included in the stability calculation. An earlier version stated this but did not implement it.
- One of two highly correlated thaw variables was removed from the regression.
- Runout volumes are sampled from recorded failures. A power-law distribution was tested and rejected.
- The exponent for the response to rock warming was widened to 0–1.3 to match the regression estimate.

## Running locally

```
python3 -m http.server 8000
```

Open http://localhost:8000 in a browser. The map data will not load if `index.html` is opened directly as a file.

## Rebuilding the data

Run `model/0_download.sh`, `model/run.sh`, `model/v2/download.sh` and `model/v2/run.sh` in that order. Some inputs must be downloaded manually and are listed by the download script. The version 1 scripts are still required because they prepare the climate and population inputs.

## Sources and licenses

Datasets, equations and models are listed in [CITATIONS.md](CITATIONS.md). License terms are listed in [DATA_LICENSES.md](DATA_LICENSES.md). The GEM seismic hazard data are restricted to non-commercial use.
