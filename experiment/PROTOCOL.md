# Protocol: the origami network (pre-registered 2026-12-20, before the main run)

## Question
Can we watch a small ReLU network fold space until a folded paper object
becomes separable by flat cuts? And do the folds show up in the
Jacobian (a crease pattern on the paper) and the gradient (cliffs at colour edges)?

## Pilot (exploration, used only to choose the design)
The pilot used data seed 0 and model seeds 0–9.
- Linear stack (no ReLU): 32% (chance is 33%).
- 3-3-3 ReLU: about 5/10 seeds at ≥95%. 3-3-3-3 with a +0.1 hidden-bias initialisation: 7/10.
- 3×5 deep and narrow: mostly dead. 16-16-3: 9/10 at ≥98%.
- This led to two changes: a +0.1 initial bias on the hidden layers, and 4000 steps.

## Main run design (fixed)
- **Data:** a hand fan with 6 pleated panels, 180° open, pleat height 0.35 and colours repeating A B C A B C (3 classes). Train set: 1500 points (data seed 11). Test set: 1500 points (data seed 12). Inputs are standardised on the training set.
- **Training:** full-batch Adam, lr 0.01, 4000 steps, cross-entropy.
- **Models** (seeds 100–119, which the pilot never used):
  - `linear`: 3-3-3-3, no activation (5 seeds; it is deterministic up to init)
  - `narrow`: 3-3-3-3 ReLU, the "apprentice" whose every layer can be drawn exactly in 3D
  - `wide`: 16-16-3 ReLU, the "master" (the wide layers are drawn through PCA)
  - `deep`: 3×8 ReLU, the depth-wall check
  - `wine`: 3-3-3-3 ReLU and linear on UCI Wine PCA-3 (70/30 stratified split, split seed 0)
- **Success** means test accuracy ≥ 95%.
- **Which seed to show:** the lowest-numbered `narrow` seed that succeeds. It is fixed by this rule before anyone sees a picture. All 20 seeds also appear in a gallery.

## Predictions
| # | Prediction | Pass if |
|---|---|---|
| P1 | One straight cut cannot do it | linear test acc ≤ 40% for every seed |
| P2 | The apprentice usually learns to fold | ≥ 12/20 narrow seeds succeed |
| P3 | Spare paper (width) makes folding reliable | ≥ 17/20 wide seeds succeed |
| P4 | Depth wall | fewer deep (3×8) seeds succeed than narrow (3×4) seeds |
| P5 | Failures are dead creases | mean dead units per seed is higher in failed narrow seeds than in successful ones |
| P6 | Folding stacks same colours together | in the shown seed, (mean within-colour spread ÷ mean between-colour centroid distance) in the last hidden layer is ≤ 50% of the same ratio in the input |
| P7 | The paper is really folded (turned over), not only squashed | on the dense paper grid, the shown seed's last hidden layer has ≥ 2% of points with det J > 0 and ≥ 2% with det J < 0 |
| P8 | Training adds creases | linear pieces on the paper: final > initial, for the shown seed |
| P9 | Cliffs sit on colour edges | median ‖∂p/∂x‖ for test points within 3° of a colour edge is ≥ 5× the median for points more than 10° from any colour edge (shown seed) |
| P10 | Real data needs few folds | wine: narrow ReLU median test acc ≥ 93%, and its gain over linear is ≤ 3 points |

All results are reported in `results/summary.json` and in the article, including the predictions that fail.

## Post-registration notes (added after the sweep, before any figures)
- No wine seed reached 95%. The wine model to display is therefore chosen by a rule added afterwards: the lowest-numbered seed whose test accuracy is at or above the family median. It is a display choice, not a prediction.
