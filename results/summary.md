# Results

Network: 2000 firms, 12 sectors, 15347 supply links.

## Economic systemic risk of individual firms

* median ESRI 0.1%, 208 firms (10.4%) above 1%, 13 firms above 5%
* rank correlation between firm size and ESRI: 0.65

| Firm | Sector | Size (share of output) | Size rank | ESRI |
|---|---|---|---|---|
| 693 | 0 | 1.3% | 4 | 20.9% |
| 692 | 1 | 0.8% | 10 | 12.0% |
| 242 | 0 | 0.4% | 20 | 9.7% |
| 1870 | 0 | 0.1% | 127 | 8.9% |
| 1491 | 5 | 0.3% | 30 | 8.2% |
| 1042 | 1 | 0.5% | 16 | 7.6% |
| 1772 | 5 | 0.1% | 124 | 7.2% |
| 542 | 5 | 0.6% | 12 | 6.9% |
| 1482 | 0 | 0.3% | 37 | 6.5% |
| 886 | 1 | 0.3% | 31 | 6.0% |

## Firm-level versus sector-level data

98 firms (the 10 riskiest and 90 random ones) were evaluated again using only sector-level flows, as available from input-output tables.

* rank correlation with the firm-level ESRI: 0.90
* for the 10 riskiest firms the sector-level estimate is on average 42.9% of the firm-level value

## Redundancy policy

Customers that buy more than half of an essential input from one of the 10 riskiest firms move 30% of that volume to a second supplier.

| Firm | ESRI before | ESRI after |
|---|---|---|
| 693 | 20.9% | 18.8% |
| 692 | 12.0% | 10.7% |
| 242 | 9.7% | 11.3% |
| 1870 | 8.9% | 5.9% |
| 1491 | 8.2% | 7.6% |
| 1042 | 7.6% | 8.4% |
| 1772 | 7.2% | 5.3% |
| 542 | 6.9% | 7.9% |
| 1482 | 6.5% | 5.2% |
| 886 | 6.0% | 5.1% |

Sum over the 10 firms: 94.1% before, 86.2% after.

## Agent-based recovery (mean of 5 runs)

| Scenario | Week 0 | Week 2 | Week 4 | Week 8 | Week 12 |
|---|---|---|---|---|---|
| no adaptation | 20.9% | 20.9% | 20.9% | 20.9% | 20.9% |
| rewiring, 5% spare capacity | 20.9% | 14.2% | 7.6% | 3.3% | 2.4% |
| rewiring, 10% spare capacity | 20.9% | 14.1% | 6.6% | 2.5% | 1.7% |
| rewiring, slow search (10%/week) | 20.9% | 17.0% | 13.4% | 7.9% | 5.5% |

Run time: 103 s.
