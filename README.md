# Global Melt and Flood Visual System

Live site: https://connoryqueen.github.io/global-melt-flood-visual-system/

An interactive globe showing where rock-ice avalanches could turn into floods that reach people, like the August 2026 Langtang disaster in Nepal. It is a static site: no build step, server, API key or outside library.

## Host it on GitHub Pages

1. Push these files to the `main` branch, keeping `index.html` at the top level.
2. In the repository, open **Settings > Pages**.
3. Under **Build and deployment**, choose **Deploy from a branch**, then `main` and `/ (root)`, and save.
4. The site appears at `https://connoryqueen.github.io/global-melt-flood-visual-system/` after the first deploy.

It also works in a subfolder of an existing Pages site, because every path is relative.

## Preview locally

    python3 -m http.server 8000

Open http://localhost:8000. Opening `index.html` directly as a file will not load the map.

## What is here

- `index.html`: page, globe and controls
- `assets/`: globe textures, data grids, rivers, borders, past failures
- `vendor/`: three.js and fonts, stored locally
- `downloads/`: 14-band GeoTIFF and the top 5% risk cells as CSV
- `model/`: code that builds every layer

## Rebuild the data

    pip install -r model/requirements.txt
    bash model/0_download.sh    # about 3 GB
    bash model/run.sh           # needs about 8 GB of memory

This refreshes `assets/` and `downloads/`. The range shares, validation scores, class breaks and river profile in `index.html` are typed in, so update them if results change.

## Method

Seven factors are scaled 0 to 1 and combined as a weighted geometric mean: relief .25, near-thaw permafrost .20, glacier ice .15, glacier thinning .10, warming .10, melt plus rain .10, seismic shaking .10. Risk is the square root of hazard times downstream exposure.

## Limits

- Screening only. Not a forecast, and not for siting or evacuation.
- The index barely beats terrain relief alone (AUC 0.89 against 0.87 at 171 sites). Relief does better for rock-ice avalanches (0.93 against 0.89, 16 sites) and in the Americas and New Zealand (0.86 against 0.81).
- Weights are expert judgement and have not been peer reviewed.
- Greenland, Antarctica and glacial lakes are not modelled.

See `DATA_LICENSES.md` for source terms. The derived layers are for non-commercial use.
