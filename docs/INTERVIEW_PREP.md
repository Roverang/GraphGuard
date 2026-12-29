# Interview preparation

## Resume bullets

- Built a reproducible Python pipeline on 203,769 Bitcoin transactions and 234,355 links, comparing tabular models, graph features and a PyTorch GraphSAGE network for illicit transaction detection.
- Designed a time-based, leakage-mitigated evaluation, with models and thresholds fixed before one scoring of the test period; showed that features containing future information raised average precision from 0.62 to 0.77.
- Found that graph models led on validation but not on later data (0.58 for GraphSAGE against 0.62 for gradient boosting), using 10 seeds, paired bootstrap intervals and two control networks.
- Built an interactive dashboard of model comparisons, time trends and uncertainty from saved results.

## The project in 60 seconds

Money laundering involves chains of payments, so a graph model should help find it. I tested that on a public Bitcoin dataset. I trained on earlier transactions, chose settings on a middle period and scored a later period once. Graph models looked clearly better on the middle period but lost to gradient boosting on the later one. My controls showed the links did carry signal, but not enough to win. All models failed after a sudden change in the market. The lesson is that validation gains need testing on later data.

## Likely questions

**Why average precision and not accuracy?**
Only 6.5% of labelled test transactions are illicit, so calling everything legitimate scores 93.5% accuracy. Average precision measures how well illicit cases are ranked at the top.

**Why split by time?**
A real system predicts the future. A random split would mix later transactions into training.

**What leakage did you handle?**
The dataset's publisher confirmed that 108 of 166 features use later information. I excluded them, along with features whose meaning is unknown, and let messages flow only from earlier to later transactions. Normalisation across all periods cannot be undone, so I say "leakage-mitigated", not "leakage-free".

**How do you know the network used the links?**
I trained the same network without links and with shuffled links. The real links beat both, by 0.046 and 0.030 AP.

**Why did the graph models lose?**
I don't know for certain. They gained most on validation and lost most on test, which fits relational patterns changing over time. I would test it by validating over several rolling time windows.

**Why does the baseline have high AP but only 22% recall?**
AP measures ranking, while recall depends on a threshold. The threshold chosen on validation was too strict for later data. In practice I would set it from review capacity and recalibrate it.

**What happened at step 43?**
Performance fell to nearly random. Earlier work links that point to a dark-market shutdown. A deployed model would need drift monitoring and fresh labels.

**Would you deploy this?**
No. It fails after the market change, the labels cannot be checked, and the data is from 2016-2017.

**What would you do next?**
Validate over rolling windows, retrain as labels arrive, and choose thresholds by review capacity.

**How was AI used?**
Be open that an AI coding assistant helped build this. Be ready to explain any file, and rerun the pipeline yourself before an interview.
