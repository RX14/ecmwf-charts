# Plume/Density Visualization — Session Notes

## What we settled on
**Sliding 1K window + Y-only gaussian blur + 4 discrete color bands + sharp step columns**

Pipeline:
1. At each forecast step, sort the 50 PF/EF member values
2. For each pixel row (y-value), binary search to count members within [y-0.5K, y+0.5K]
3. This gives a fraction (0-1) at each (step, y-pixel) — grid is (nSteps × gridH)
4. Apply Y-only gaussian blur (sigma=4px) to stabilize band boundaries
5. Discretize into 4 ECMWF-style bands: 0.5-10%, 10-30%, 30-50%, 50-100%
6. Render to small ImageData (nSteps × gridH), drawImage with `imageSmoothingEnabled = false`
7. drawImage stretches X to fill step intervals — SHARP step columns, NO x-interpolation

## Critical design principles — NEVER violate these
- **X axis = discrete steps. NEVER smooth/interpolate horizontally.** Each timestep column is independent. drawImage nearest-neighbor for x-stretching.
- **Y axis = continuous. Smooth vertically only.** The gaussian blur and sliding window both operate in Y.
- **Time and temperature axes require FUNDAMENTALLY DIFFERENT treatment.** This is the #1 lesson.
- **Don't interpolate members between timesteps.** Evaluate density at each step independently.

## Color bands
```
[0.005, 180, 180, 220],  // 0.5%+: faint lavender
[0.10,  140, 100, 200],  // 10%+: purple
[0.30,  200,  60, 130],  // 30%+: magenta
[0.50,  240, 180,  40],  // 50%+: gold
```
These are plasma-inspired but discrete. ECMWF uses 4 bands too.

## What we tried and rejected

### KDE (Gaussian kernel density)
- Worked but smoothed in both X and Y (bad — smears across timesteps)
- Bandwidth too wide at low density, making tails too prominent
- Hard to tune gamma for both alpha and hue simultaneously
- The "right" approach for continuous density but fights the discrete step structure

### Grid binning (0.5K / 1K bins)
- Sharp rectangular blocks — good concept but bin edges were distracting
- Tried: bilinear interp (spread energy too far), cosine interp (not flat-topped), 
  flat-top kernel + cosine fade (circular overlap artifacts from additive composition),
  drawImage smoothing (blurred everything including x), box blur (spread energy in both directions)
- Fundamental problem: any 2D smoothing of discrete bins creates artifacts

### Continuous plasma colormap
- Alpha gamma + hue gamma approach — looks beautiful but noise at low density is visible
- Discrete bands hide the noise because small fraction changes don't change the color
- Tested: alpha=0.5/hue=1.0 (best continuous), alpha=0.3/hue=0.7, alpha=0.7/hue=1.0, etc.

### ECharts native heatmap
- Doesn't size cells properly on continuous axes — renders tiny dots not rectangles
- Custom series with renderItem works but we preferred canvas for control

### Percentile bands (what ECMWF Magics actually does)
- Source code found in github.com/ecmwf/magics — `EpsPlume::timeserie()` in EpsGraph.cc
- Just sorts members, draws nested filled polygons between percentile pairs
- Standard levels: 0, 12.5, 25, 37.5, 62.5, 75, 87.5, 100
- NO binning, NO KDE, NO smoothing — pure order statistics
- Cannot show bimodal splits (just nested envelopes), so rejected for our use case

## ECMWF "probability for 1°C intervals" (image #27)
- Different from the Magics EpsPlume code
- Likely uses the sliding window approach: for each point, count members within ±0.5K
- NOT fixed grid bins — continuous evaluation, 1K is the window width not the bin size
- 4 probability categories with contour-like boundaries

## Meteogram
- Uses additive Float32Array pixel buffer at native resolution (dataW × gridH)
- All member types (PF, CF, FC) through same plasma colormap — no separate grey for FC
- Alpha gamma 0.5, hue gamma 1.0 (the "D" option from A/B/C/D comparison)
- Still uses continuous plasma, NOT the discrete bands

## Plasma colormap
- 11 matplotlib control points interpolated to 256-entry LUT
- Stored in PLASMA Uint8ClampedArray at module level
- Control points: [13,8,135] → [62,4,156] → ... → [240,249,33]

## Performance
- Sliding window approach: ~5ms (nSteps × gridH × log(n))
- Y blur: ~2ms (nSteps × gridH × kernel_width)
- Total: well under 10ms

## Still TODO (from task list)
- #6 Ensemble meteogram — in progress, needs to adopt the new density approach?
- #7 Derived params: wind speed from 10u/10v
- #8 tp unit conversion (m → mm)
- #4 Better tooltips — done (P10/P50/P90)
- #9 Responsive layout
- #10 Run comparison overlay
- User mentioned wanting: remove median line, remove CF/FC bold lines, 
  shared maxDensity normalization when toggling between models

## boxBlur function
Still in the file (unused now since we use gaussian blur). Can be removed.

## Files modified (uncommitted)
- web/src/chart.tsx — massive changes from KDE to sliding window
- Last committed state: KDE + plasma (commit 4281b27)
