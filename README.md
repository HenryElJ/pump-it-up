# Pump it Up

Predict the operating condition of Tanzanian water points for DrivenData’s
[Pump it Up competition](https://www.drivendata.org/competitions/7/pump-it-up-data-mining-the-water-table/).
Each prediction assigns one `status_group` label to a water point.

- `functional`
- `functional needs repair`
- `non functional`

The competition scores classification accuracy, the fraction of correct
predictions. Track per-class recall and a confusion matrix alongside accuracy
to see which conditions the model misses.

## Getting started

The repository currently contains the project structure and dependency pins.
For local development with Python 3.13 on macOS or Linux, run these commands
from the repository root.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab
```

The pins cover direct dependencies. Record the resolved environment with each
experiment so that indirect dependency versions can also be reproduced.

Keep the official training features, labels, test features and submission
template in the local `data/` directory. Use only competition files and keep
the originals private and unchanged.

## Roadmap

1. **Validate inputs.** Implement loading in `src/` and test ID alignment
   with synthetic fixtures in `tests/`. Reserve a stratified 20% holdout
   with seed 42 for a final check before exploring the development set.
2. **Explore the development set.** Use `notebooks/` to examine class balance,
   missing values, categorical cardinality and possible duplicate records.
   Keep related records together across splits if duplicates could leak.
3. **Establish a baseline.** Compare a majority-class predictor with logistic
   regression on the same five stratified folds shuffled with seed 42.
   Fit numeric median imputation and scaling plus categorical missing-value
   handling and one-hot encoding inside each fold. Ignore unseen categories
   during transformation so validation can handle new values.
4. **Improve and evaluate.** Compare tree ensembles and feature changes using
   mean accuracy and fold variation. Check geographic generalization by
   holding out regions. Evaluate the selected pipeline once on the holdout.
5. **Prepare predictions.** Refit the selected pipeline on all labeled rows.
   Match predictions by ID to the official template, verify its order and
   schema, and save the result locally in `submissions/`.
