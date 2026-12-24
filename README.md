# Global Melt and Flood Visual System

An interactive globe of large rock-ice failures that can turn into floods: how often they may happen, how far they may run, and how that could change to 2100.

**Live site:** https://connoryqueen.github.io/global-melt-flood-visual-system/

**How each step works, with evidence and weak points:** https://connoryqueen.github.io/global-melt-flood-visual-system/methods.html

This is a research screening tool. It is not a forecast, and it must not be used for siting or evacuation.

## What is in it

- A global 0.1° map of modelled failure rate and expected people exposed.
- 72 location dashboards. They open as you zoom in, or from a link such as `#loc=blatten-birch-glacier&y=2050&s=ssp245&b=30`.
- A 2025–2100 time slider with three warming pathways, glacier area and estimated rock temperature.
- A simulated failure for each location: speed-up, avalanche, then flood, at modelled speeds.
- A look back at the Blatten 2025 acceleration.

## The model in five steps

1. **Physics.** Rock temperature (Boeckli et al. 2012), warming conducted to 15 m, and ice-joint strength (Mamot et al. 2018) give the share of steep ground losing its ice bond, now and at +1 to +5 °C.
2. **Multi-level regression.** Physics, terrain, ice, fault, shaking and rock-type terms per cell, nested in 27 mountain ranges and regions.
3. **Yearly rates.** 70 recorded failures of at least 1 million m³ in 2000–2025 set the scale.
4. **Runout.** A Voellmy block model on real flow paths, with friction fitted to 31 events.
5. **Future.** OGGM glacier projections and IPCC AR6 warming levels, with the two unknown sensitivities varied over their full range.

## How well it does

| Test (whole ranges held out, exact cells) | Full model | Without climate terms | Relief alone |
|---|---|---|---|
| Glacier terrain worldwide | 0.86 | 0.87 | 0.82 |
| Inside each range | 0.86 | 0.86 | 0.78 |
| Rock and rock-ice failures, inside ranges | 0.89 | 0.90 | 0.87 |
| All cold, steep terrain | 0.92 | 0.93 | 0.88 |

Fitted on failures up to 2012, it placed 92% of the 39 later cells in its top 10% of area; relief alone placed 69%. The climate terms do not improve predictive skill, so the results do not show that warming predicts the next site. In a Langtang hindcast with 100 million m³, 24% of runs reached the border at 20.6 km, which the real event did. Leaving each of the 31 runout events out in turn, the 80% range caught 81% of them.

## Changes after the defensibility review

- The rock-temperature equation's 1.62 °C error is now averaged over in the physics. An earlier version said so but did not do it.
- One of two overlapping thaw terms was removed because their signs could not be explained.
- Runout volumes are drawn from recorded failures. A power law was tested and rejected.
- The assumed response to thaw now spans 0 to 1.3, matching what the fitted term implies.

## Run it locally

```
python3 -m http.server 8000
```

Then open http://localhost:8000. Opening `index.html` as a file will not load the map data.

## Rebuild

`model/0_download.sh`, `model/run.sh`, `model/v2/download.sh`, then `model/v2/run.sh`. A few inputs must be placed by hand; the script lists them. The first-version index scripts remain because they prepare the climate and population inputs.

## Sources and terms

Every dataset, equation and model is listed in [CITATIONS.md](CITATIONS.md). Terms are in [DATA_LICENSES.md](DATA_LICENSES.md). The GEM seismic input is non-commercial.
