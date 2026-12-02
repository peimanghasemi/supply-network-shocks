# supply-network-shocks

How does the failure of a single firm spread through an economy, which firms are systemically important, and how quickly does the network heal when firms look for new suppliers?

This project combines two views on these questions:

1. **Short run, no reaction.** A cascade model on a firm-level production network computes the **Economic Systemic Risk Index (ESRI)** of every firm, following the approach of Diem, Borsos, Reisch, Kertész and Thurner (2022). ESRI is the share of the economy's total output that is lost when the firm defaults.
2. **Weeks after the shock, firms adapt.** An **agent-based model in Mesa** lets firms that are short of an input search for a new supplier, and lets suppliers with spare or idle capacity take over. The cascade model is rerun every week, so the recovery of one firm helps its customers and suppliers.

## The model

**Network.** Real firm-to-firm data (VAT or payment records) is confidential, so a synthetic network is generated with the features that matter for shock propagation:
- 2,000 firms in 12 sectors, with heavy-tailed firm sizes
- buyers prefer large suppliers, so a few firms supply very many customers
- sectors run from upstream (raw materials, energy) to downstream (final goods, services)
- essential inputs only come from further upstream; non-essential inputs, such as services, can come from any sector

**Production.** Each firm uses a generalized Leontief production function:
- **Essential inputs:** a missing essential input limits production to the share of that input that still arrives, and the scarcest essential input decides.
- **Non-essential inputs:** a missing non-essential input lowers production only in proportion to its weight.

**Cascade.** Two cascades are computed:
- **Downstream:** a supply shortage propagates to customers.
- **Upstream:** firms that produce less order less from their suppliers, while final demand is unchanged.

A supplier that sells less only because its customers order less can still deliver, so lost demand does not feed back into supply.

**Agents.** Every week:
- a firm that is short of an input finds, with probability `search_prob`, a replacement supplier in the same sector
- suppliers are chosen in proportion to their free capacity, which is spare capacity plus volume freed by lost customers

## Results

All numbers come from `python scripts/run_all.py` (about 2 minutes). See `results/summary.md` for the full tables.

![ESRI](results/esri.png)

**Systemic risk is concentrated.**
- The median firm has an ESRI of 0.1%.
- Only 13 of 2,000 firms would cost the economy more than 5% of its output if they failed.
- The riskiest firm accounts for 1.3% of output but its default removes **20.9%**.

**Size explains only part of it.**
- The rank correlation between firm size and ESRI is 0.65.
- The fourth riskiest firm is only the 127th largest. It is a raw-material supplier on which many producers depend for an essential input.

**Sector-level data misses the extreme cases.**
- Repeating the same defaults with only sector-level flows, as in input-output tables, ranks firms reasonably well (rank correlation 0.90).
- But for the 10 riskiest firms it estimates on average only **43%** of the true loss, because it spreads a firm's failure over its whole sector and ignores who actually depends on whom.

**Redundancy helps, but only if it diversifies.**
- In this experiment, customers that buy more than half of an essential input from one of the 10 riskiest firms move 30% of that volume to a second supplier.
- This lowers the summed ESRI of these firms from 94% to 86%.
- For three of them it *increases*, because the volume moved to the largest alternative supplier, which was itself one of the risky firms. Redundancy has to point away from other hubs, otherwise the risk just moves.

![Recovery](results/recovery.png)

**Adaptation matters more than buffers.** After the default of the riskiest firm, without any reaction the loss stays at 20.9%.

| Scenario | Week 4 | Week 12 |
|---|---|---|
| Firms rewire, 5% spare capacity | 7.6% | 2.4% |
| Firms rewire, 10% spare capacity | 6.6% | 1.7% |
| Firms rewire but search slowly (10% chance per week) | 13.4% | 5.5% |

Doubling spare capacity changes little, while slow search more than doubles the remaining loss. In this setting, the speed at which firms find new suppliers matters more than how much spare capacity exists.

## Run it

```bash
pip install -e ".[dev]"
python scripts/run_all.py
pytest -q
```

## Layout

```
src/supplyshock/
  network.py       synthetic production network, redundancy policy
  propagation.py   generalized Leontief cascade, ESRI, sector-level comparison
  abm.py           Mesa agents: supplier search and rewiring after a default
scripts/run_all.py all experiments, tables and figures
tests/             unit tests (cascade logic, ESRI bounds, rewiring)
results/           output of the last run
```

## References

- Diem, C., Borsos, A., Reisch, T., Kertész, J., Thurner, S. (2022). Quantifying firm-level economic systemic risk from nation-wide supply networks. *Scientific Reports* 12, 7719.
- Diem, C., Borsos, A., Reisch, T., Kertész, J., Thurner, S. Estimating the loss of economic predictability from aggregating firm-level production networks. arXiv:2302.11451.
- Reisch, T., Borsos, A., Thurner, S. Supply chain network rewiring dynamics at the firm-level. arXiv:2503.20594.
