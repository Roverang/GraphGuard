# Dataset research

Checked on 2026-12-29. Elliptic has since been downloaded and verified ([quality report](../reports/DATA_QUALITY.md)); no other dataset has been downloaded. Facts come from publisher pages, papers and official repositories. Items marked **unverified** could not be confirmed from a primary source.

## Recommendation

- **Primary: Elliptic Bitcoin dataset**, using only the features its publisher has not flagged as containing future information.
- **Conditional fallback: IEEE-CIS Fraud Detection**, subject to its licence and a workable graph, with a graph built from shared card, address and email attributes.

Elliptic is the only candidate that combines real data, a native graph, usable time order, a clear licence and a working official download.

## Comparison

| | Elliptic | Elliptic++ | DGraph-Fin | IEEE-CIS | PaySim |
|---|---|---|---|---|---|
| Real data | Yes | Yes | Yes | Yes | No, simulated |
| Official download | Kaggle, 697 MB | Google Drive | **Host does not resolve** | Kaggle, after joining the competition | Kaggle, 494 MB |
| Licence | CC BY-NC-ND 4.0 | None stated in the repository | Agreement required; full text not reachable | Non-commercial (**unverified**, second-hand) | CC BY-SA 4.0 |
| Native graph | Transaction to transaction | Transactions and wallets | User to emergency contact | No, must be built | Sender to recipient |
| Size | 203,769 nodes, 234,355 edges | Same, plus 822,942 wallets | 3,700,550 nodes, 4,300,999 edges | 590,540 labelled rows | About 6.36 million rows |
| Positive labels | 4,545 illicit | 4,545 transactions, 14,266 wallets | 15,509 fraudsters | About 3.5% | 8,213, about 0.13% |
| Positive share of labelled data | 9.8% | 9.8% (transactions) | 1.3% | 3.5% | 0.13% |
| Unlabelled | 157,205 nodes | 157,205 transactions | 2,474,949 background nodes | Competition test set | None |
| Time | 49 steps, about two weeks apart | Same 49 steps | Edge timestamps; no label dates documented | Seconds from a reference time | 744 hourly steps |
| Leakage-safe evaluation | Yes, on a feature subset | Weak without rebuilding features | Weak | Possible, but labels follow entity links | Possible, but tests the simulator |
| Fits this machine | Yes | Yes for transactions; wallets need care | Probably, with sampling on the GPU | Yes for tabular; graph needs edge limits | Yes, with care |

Hardware rows are estimates from the published sizes, not measurements. For example, Elliptic's 166 features take about 135 MB as 32-bit floats.

## Elliptic (primary)

**Labels.** Transactions are labelled by whether the entity that created them is licit or illicit. Illicit covers scams, malware, terrorist organisations, ransomware and Ponzi schemes [1]. This is closer to anti-money-laundering than to payment-card fraud, and the write-up must say so. The labels come from Elliptic's own investigators and heuristics, so they are not independently verified.

**Time.** Each step is a separate connected component, and no edges cross steps [1]. A temporal split therefore cuts no edges.

### Known leakage

Two sources agree on the main problem: Elliptic's notice of 9 December 2026 [1] and Šafář et al. [4], who recovered the feature meanings and rebuilt the documented ones exactly. The paper and the authors' feature table [12] were read in Phase 01.

| Columns | Count | Content | Use here |
|---|---|---|---|
| f1 | 1 | Time step | Splitting only |
| f2-f22 except below | 18 | Documented properties of the transaction | **Primary baseline** |
| f4, f8, f16 | 3 | Transaction-level, meaning unknown | Excluded: not verified |
| f23-f94 | 72 | Address history up to block 575,059 | Excluded: uses the future |
| f95-f130 except below | 30 | Statistics of parent transactions | Separate experiment only |
| f113-f118 | 6 | Parent statistics, meaning unknown | Excluded: not verified |
| f131-f166 | 36 | Statistics of child transactions | Excluded: uses the future |

The machine-readable version is `configs/elliptic_features.toml`.

Šafář et al. describe three kinds of leakage, plus a graph problem:

| Finding | Paper's proposed fix | What GraphGuard can do |
|---|---|---|
| Values were normalised with whole-dataset statistics | Normalise with training data only | Cannot be undone; disclose it |
| Address features use the future | Compute them as of each transaction | Exclude f23-f94 |
| The same addresses, and labels derived from them, appear in training and test | Splits that share no addresses | Not possible with Elliptic alone; disclose it |
| Neighbourhoods are cut off at each time step | Sample complete neighbourhoods by hops | Not possible with Elliptic alone; disclose it |

### Remaining risks

**The experiment is leakage-mitigated, not leakage-free.**

- **Shared addresses are the most serious remaining problem.** Labels follow the input address, so a model may recognise known entities. Removing the address features takes away the direct signal but not the dependence. Another study found that 26.6% of test transactions share an input address with a labelled training transaction [6]. The paper's authors advise using Elliptic-derived data only for training, with a separate test set that shares no addresses. We cannot claim performance on unseen entities.
- **Parent statistics see more than the released graph.** They were computed from all neighbours on the blockchain, while GNNs see only the released edges. Comparing the two directly would be unfair, so they are reported separately.
- **Block height reveals time.** f101-f106 describe the block height of parent transactions and may act as a time marker.
- **Child statistics.** The paper does not discuss f131-f166 as leakage; that finding comes from Elliptic's notice.
- **Distribution shift.** A dark market closed at step 43, and all methods in the original paper did poorly afterwards [2].
- **Labels cannot be checked independently**, because the link to real-world entities was not released.

### Licensing limits

Elliptic's CC BY-NC-ND 4.0 licence prohibits sharing modified versions. The paper's authors therefore did not release a corrected dataset or their transaction mapping. GraphGuard will not share converted or derived data either. Their feature table has no stated licence, so we cite it and describe the features in our own words. Their dataset builder is GPL-3, so its code must not be copied into this MIT project.

### What earlier work suggests

These are other authors' results, not GraphGuard's:

- The 2019 paper reported random forest ahead of its graph convolutional networks on illicit-class F1 [2].
- A 2026 preprint found random forest (F1 0.821) ahead of its best GNN (0.689) when test-period graph structure was withheld from training. Shuffled edges also beat real ones [3]. It used the original features, including the leaky ones, so it does not settle the question.
- On Elliptic++ wallets, removing leakage cut random forest F1 from 0.846 to 0.291 [5].

A negative or null result for graph methods is therefore plausible, and would be a valid finding.

## IEEE-CIS (fallback)

**For:** real e-commerce card transactions from Vesta, time-ordered, with a rich feature set.

**Against:**
- It has no native graph. Any graph depends on our choice of linking attributes.
- **Its labels follow entity links.** A Vesta representative said on the competition forum that once a chargeback is reported, later transactions linked by user account, email or billing address are also marked as fraud [7]. A graph built on those attributes would partly rediscover the labelling rule, which biases the comparison towards graph methods.
- Transactions are treated as legitimate only after 120 days without a report [7], so labels near the end of the period may be incomplete.
- The meaning of many features is hidden.

If it is used, the evaluation must also report results for entities not seen in training.

## Not selected

- **Elliptic++.** Shares Elliptic's leaky features and adds wallet features computed over each address's full history [5]. The GitHub repository states no licence [8]. Its address links could later support a check for shared addresses, if the licence question is settled.
- **DGraph-Fin.** The strongest alternative on paper: real loan-default fraud and a native graph [9]. On the check date `dgraph.xinye.com` returned "non-existent domain" from three DNS resolvers, including Cloudflare and Google. The official loader still points there [10]. Third-party mirrors exist without clear terms. The original paper also uses a random 70/15/15 split and documents no label dates, so a temporal split would be weak. Reconsider if the official source returns.
- **PaySim.** Simulated, so results would describe the simulator's fraud rules rather than real behaviour. The publisher also says the four balance columns must not be used for fraud detection [11].

## Sources

1. Elliptic Data Set, Kaggle, including "Known issues (updated 9 Dec 2026)": https://www.kaggle.com/datasets/ellipticco/elliptic-data-set
2. Weber et al. (2019): https://arxiv.org/abs/1908.02591
3. Maganti (2026), preprint: https://arxiv.org/abs/2604.19514
4. Šafář et al. (2026), "The enemy of reproducibility is opacity": https://doi.org/10.1016/j.fsidi.2026.302124 (read in full from the authors' university copy)
5. Liang, Trimborn and van Giersbergen (2026), preprint: https://arxiv.org/abs/2611.04000
6. Uddin (2026), preprint: https://arxiv.org/abs/2611.29744
7. Vesta forum reply on labelling, as quoted in search results: https://www.kaggle.com/c/ieee-fraud-detection/discussion/101203
8. Elliptic++ repository: https://github.com/git-disl/EllipticPlusPlus
9. Huang et al. (2022), DGraph: https://arxiv.org/abs/2207.03579
10. PyTorch Geometric DGraphFin loader: https://github.com/pyg-team/pytorch_geometric/blob/master/torch_geometric/datasets/dgraph.py
11. PaySim, Kaggle: https://www.kaggle.com/datasets/ealaxi/paysim1
12. Feature table by the authors of [4]: https://github.com/nesfit/DeanonymizedEllipticBitcoinDataset

IEEE-CIS row count and fraud rate come from papers that use the dataset, such as https://arxiv.org/abs/2208.14417 for the 3.5% rate. The non-commercial term is quoted by a third party (https://github.com/SmartMobileHouse/fraud-decision-lab/blob/main/DATA_LICENSES.md); the official rules page could not be read without a browser. PaySim's fraud count comes from https://arxiv.org/abs/2601.21789, and its exact row count was not confirmed on the publisher's page.
