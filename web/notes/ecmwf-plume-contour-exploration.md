# Plume Contour Exploration — Session 2

## What we tried (all on top of marching squares contouring)
1. **Adaptive KDE** on 0.2K grid — smooth contours but hexagonal isolated blobs (cell aspect ratio)
2. **Sliding window counting** (0.2K grid) — noisy/ugly, per-member oscillation visible
3. **Sliding window counting** (0.1K grid) — same noise, finer
4. **Fixed 1K bins** — clean contours! Stable data, no noise. Best match to ECMWF shape.
5. **Fixed 0.5K bins + 1K window sum** — finer resolution, correct probability scale
6. **Fixed bins + gaussian blur + marching squares** — rounded corners but blur-leak artifacts at bin boundaries
7. **Stamp approach** (per-member ±0.5K rectangles, painted low-to-high) — clean but gap issues
8. **Smooth CDF (Fritsch-Carlson spline)** — still noisy, doesn't fix fundamental N=50 issue
9. **Per-step threshold crossing** (various methods) — always noisy without 2D contouring

## Key findings

### ECMWF's approach (reverse-engineered from visual evidence)
- **Fixed 1K integer-aligned bins** — confirmed by isolated member stamps NOT centered on member values
- **Bin boundary artifacts visible** in their charts too (thin horizontal stripes at integer boundaries)
- **2D contouring** — confirmed by smooth contours flowing between timesteps (geopotential chart #40)
- **"Probability for 1°C intervals" is literal** — count members per fixed 1K bin
- **4 bands**: 0.5-10%, 10-30%, 30-50%, 50-100%
- **Rendering**: likely Magics library with its own contouring algorithm (not standard marching squares)

### Why KDE+plasma was better
- The continuous plasma colormap naturally handles the density gradient without threshold crossing noise
- Alpha gamma (0.5) makes edges visible while body stays warm-colored
- No discrete bands = no threshold crossing problem at all
- The fundamental issue: with N=50 members and discrete thresholds, ANY counting/binning approach creates noisy boundaries
- The continuous density approach sidesteps this entirely

### What marching squares does well
- Turns noisy grid data into smooth contour boundaries
- 2D connectivity regularizes the output
- Grid resolution acts as natural low-pass filter
- Fixed bins + marching squares produced the most ECMWF-like output

### What marching squares does poorly
- Hexagonal artifacts from bad cell aspect ratio (wide X steps, short Y cells)
- Diagonal cuts across step boundaries look unnatural
- Per-step data wants sharp X edges, but marching squares wants smooth X transitions

### Density estimation methods compared
| Method | Smooth? | Noise at N=50? | JS complexity |
|--------|---------|----------------|---------------|
| Rectangular window (sliding) | No — step function | Very noisy | Trivial |
| Fixed 1K bins | No — step function | Stable per bin | Trivial |
| Gaussian KDE (Silverman) | Yes | Some, oversmooths bimodal | ~20 lines |
| Adaptive KDE (Abramson) | Yes | Less noise, wide tails | ~50 lines |
| Smooth CDF spline | Yes | Still oscillates | ~60 lines |

### The fundamental tension
- **Discrete thresholds** (ECMWF-style bands) require finding where density crosses specific levels
- With N=50, density near threshold boundaries oscillates regardless of estimation method
- Post-processing (hysteresis, PELT, gap merging) helps but doesn't eliminate the problem
- **Continuous colormap** (plasma) avoids the problem entirely — no threshold to cross
- ECMWF solves it with fixed bins (stable values) + sophisticated contouring (smooth rendering)
- Our marching squares isn't as good as Magics' contouring

### Spaghetti styling explored
- 0.5px/0.15 opacity — too faint
- 4px/0.06 opacity — thick but invisible  
- 1px/0.25 opacity — good balance
- CF: slightly more opaque blue (0.45)
- FC: black at 0.35 opacity
- Median line removed — adds clutter, P50 tooltip is enough

## Decision
Going back to KDE+plasma (committed version) as the density visualization. The discrete band approach needs better contouring than we can implement to match ECMWF quality. The continuous colormap is more honest about the data.

Keeping: spaghetti at 1px/0.25, no median line, CF/FC subtle differentiation.
