# Can moderate earthquakes predict how often the great ones happen?

## Question and data

The Gutenberg-Richter law says earthquakes get rarer by a constant factor for each step up in magnitude. I fitted it on 9,712 moderate earthquakes (M5.5 to 6.9) from 1990 to 2009, then used it to predict the number of large ones in 2010 to 2025. The data are the 61,087 earthquakes of magnitude 5 or more in the USGS catalog for 1990 to 2025.

## Method

`log10 N(>=M) = a - bM`. The slope b is estimated by maximum likelihood on a closed window with 0.1 magnitude bins, so no earthquake of magnitude 7 or more enters the fit. Intervals come from resampling whole years 4,000 times, because aftershocks cluster, plus Poisson noise for the future count.

## Results

b = 1.027 (95% interval 0.996 to 1.058), about 10.7 times rarer per step.

| Magnitude | Predicted 2010-2025 | 95% interval | Observed | Past count scaled by 16/20 |
|---|---|---|---|---|
| 7.0+ | 230.1 | 191 to 274 | 244 | 237.6 |
| 7.5+ | 70.5 | 52 to 91 | 81 | 80.0 |
| 8.0+ | 21.6 | 13 to 33 | 15 | 15.2 |
| 8.5+ | 6.6 | 2 to 12 | 4 | 1.6 |
| 9.0+ | 2.0 | 0 to 5 | 1 | 0.8 |

All five counts are inside the intervals. Scaling the past counts was closer for 7.0+, 7.5+, 8.0+ and 9.0+, and the law was closer at 8.5+, where there were only two past events to count.

![Forecast and yearly counts](figures/forecast.png)

Yearly counts of M7+ vary about as much as a Poisson process would (dispersion index 0.92). Counts of M5.5 to 6.9 vary far more (9.81), as expected with aftershocks.

## Limits

This is a long-run rate for the whole world. It does not say when or where an earthquake will happen. The cutoff matters: starting at 5.0 gives 260 for M7+, starting at 6.0 gives 219. Below 5.5 only about half the magnitudes are moment magnitudes, which is why the fit starts at 5.5. I had looked at the full catalog, test years included, before choosing the cutoff, so the test is not fully blind.

## Files

- `earthquake_gutenberg_richter.ipynb` notebook with equations and all outputs
- `build.py` builds the notebook, `cards.py` draws the cards, `posts.py` writes the post text
- `data/usgs_m5_1990_2025.csv`
- `forecast.csv`, `by_cutoff.csv`, `yearly_counts.csv`, `curve.csv`, `figures/`, `cards/`

Run: `python build.py`, then `python -m jupyter nbconvert --to notebook --execute --inplace earthquake_gutenberg_richter.ipynb`.

## Data

U.S. Geological Survey, ANSS Comprehensive Earthquake Catalog (ComCat): https://earthquake.usgs.gov/fdsnws/event/1/
