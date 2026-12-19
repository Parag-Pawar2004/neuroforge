# ADR 8: Competition mode reports honest, cross-fitted scores

## Status
Accepted (v2.4).

## Context
Competition workflows choose among many models, ensemble rules and decision thresholds using the same out-of-fold
(OOF) predictions they then report. That selection step makes the reported score optimistic, and the optimism grows
with the number of choices. NeuroForge's brand is that its numbers can be trusted, and beginners cannot be expected to
correct for selection bias themselves.

## Decision
1. Every model is trained with K-fold cross-validation; preprocessing is fit inside each fold.
2. Each combination rule (best single model, Caruana ensemble selection, level-2 stacking) is scored by
   **cross-fitting**: the rule is chosen on one half of the OOF rows and scored on the other half, then the halves
   swap. The rule with the best honest score wins, and the honest score is the headline number.
3. Conformal coverage is measured the same way (calibrate on one half, check on the other).
4. A practice leaderboard (hidden rows) is available when no test file exists, so users can see CV and "unseen"
   scores side by side.
5. The browser port follows the same rules; the server and browser return the same result shape, so the Assistant
   renders one card for both.

## Consequences
- Headline scores are slightly lower than in-sample OOF scores, and closer to what a private leaderboard shows.
- Ensembling costs a few extra metric evaluations; model training cost is unchanged.
- Whether cross-fitting actually predicts held-out scores better is tested in the research notebook (experiment E2);
  if it does not, the decision is to drop it and report OOF with a bias note.
