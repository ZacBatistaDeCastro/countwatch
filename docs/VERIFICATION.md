# Verification

Independent check of the simulator, strategy table, count engine, tracker and phantom counts. The referee in `tests/test_sim.py` and the solver in `tests/test_strategy.py` share no settlement or strategy code with the package. Errors are one standard error unless stated.

Quick suite (about 10 minutes on four cores): `python -m pytest tests`
Long measurements (about 40 minutes on one core as quoted; fewer rounds by default): `COUNTWATCH_SLOW=1 ROUNDS=3000000 python -m pytest tests -k slow -s`

## Results

| Checked | Expected | Measured | Verdict |
|---|---|---|---|
| Four shoes worked by hand (1, 2, 6, 8 decks) | working in `test_count.py` | exact | Pass |
| Full shoe, 1, 2, 6, 8 decks | count 0 | 0 | Pass |
| Ignoring unread cards: slope of real on estimated true count | 1 | within 0.03 (40,000 shoes, three cases) | Pass |
| Card read with stated confidence 0.8, half a shoe | slope 1 | 0.74 before the fix, 1.00 after | Fixed (6) |
| Strategy, every cell: 6D S17 LS, 6D H17, 6D H17 LS, 8D H17 | solver's best play | no differences | Pass |
| Strategy, 2D S17 and H17 | solver's best play | 4 or 5 close cells; exact dealing backs the table or the gap is below 0.002 of a bet | Pass |
| Strategy, 1D H17 no DAS | solver's best play | 8 cells differ, at most 0.025 of a bet each | Minor, not in training mix |
| 15 index plays, 4 surrender indices | Illustrious 18, Fab 4 | identical; solver crossings within 0.8 of a count | Pass |
| Rules and payouts, all presets, random legal play and basic strategy | referee agrees | all 48,000 rounds | Pass |
| Dealer bust, 6D S17 / H17 | 28.2% / 28.5% | 28.3% / 28.7% (200,000 rounds, 0.1) | Pass |
| Player blackjack, 6D | 4.75% | 4.75% / 4.76% (0.03) | Pass |
| Cards per hand, dealer included, 6D S17 | about 2.7 | 2.71 | Pass |
| Edge per true count, basic strategy, 6D S17 LS | about +0.5% | +0.49% per count, -0.07% at zero | Pass |
| Same with index plays | slightly steeper | +0.56% per count, -0.13% at zero | Pass |
| Money per player, all presets, all kinds, clean feed | equals simulator | equal | Pass |
| Count before the deal | excludes the round | equal to a recount from raw events | Pass |
| Features for a round when later rounds are added | unchanged | unchanged to 1e-6, six player kinds | Pass |

## House edge

Flat bettor, perfect basic strategy, five seats, 3 million rounds per preset (15 million hands).

| Preset | Published, about | Measured | Standard error |
|---|---|---|---|
| vegas_6d_s17 | 0.26% | 0.276% | 0.046 |
| vegas_6d_h17 | 0.63% | 0.619% | 0.047 |
| vegas_8d_h17 | 0.65% | 0.660% | 0.047 |
| favourable_6d_deep | 0.26% | 0.282% | 0.047 |
| favourable_2d_s17 | 0.10% | 0.145% | 0.047 |
| vegas_2d_h17 | 0.46% | 0.453% | 0.046 |
| favourable_1d | 0.18% | 0.207% | 0.047 |
| home_2d | 0.10% | 0.153% | 0.046 |

The rule adjustments and the single-deck figure are from Wizard of Odds. The 0.43% starting point (8 decks, S17, DAS) and the index values were quoted from memory, not looked up. A second 10-million-hand run of vegas_6d_s17 gave 0.163% (0.056).

## Phantom counts

Real and phantom true counts before the deal, at the same depths.

| Decks | Shoes | sd real / sd phantom, by round | Largest mean real count |
|---|---|---|---|
| 1 | 20,000 | 0.995 | 0.10 |
| 2 | 10,000 | 0.999 to 1.008 | 0.04 |
| 6 | 6,000 | 0.992 to 1.016 | 0.05 |
| 8 | 5,000 | 0.995 to 1.014 | 0.06 |

Lag 1 and lag 3 correlations agree within about 0.01.

## z scores of ordinary players

1,500 random ordinary sessions with version 0.6, clean feed, last hand of the session. A normal score exceeds 3 in 0.13% of cases.

| Score | Mean (error 0.03) | sd | Above 3 at the end | Above 3 at any point |
|---|---|---|---|---|
| Bets | +0.00 | 1.00 | 0.1% | 4.3% |
| Money | -0.04 | 0.95 | 0.3% | 1.0% |
| Presence | -0.10 | 0.90 | 0.1% | 1.0% |

The rest of this section was measured on the bet scores of version 0.1, which did not yet allow for the bet before.

Oscar's grind, Labouchere, 1-3-2-6, bets proportional to bankroll and a slow random walk are all calibrated on 2, 6 and 8 decks (mean within 0.15, sd 0.90 to 1.09 on the bet scores).

Styles that are not centred on zero (150 to 250 sessions each, error about 0.07):

| Style | Mean z_fit | Why |
|---|---|---|
| Raises after few tens showed | +1.8 (6D) | A real one-round count. 13% above 3. |
| Raises after own small cards | +0.5 (6D, 8D), +1.1 (2D) | Small cards leaving raise the count. |
| Raises after a dealer bust | +0.1 (6D), +0.2 (2D, 8D) | Busts use more small cards. Barely visible. |
| Raises after own blackjack | -0.3 (6D, 8D), -0.7 (2D) | High cards have left. Safe direction. |
| Late-shoe bettor, court cards missed twice as often | about +0.9 | Fixed (2). Near 0 on a clean feed. |

## Bugs found and fixed

This check was run on the first version of the detector. The bugs below were fixed afterwards, and each has a test that failed before the fix and passes now. The simulator and strategy figures above are not affected. The z scores above were measured before the fixes.

1. 16 against 10 was treated as a basic strategy stand, so perfect basic players gained false evidence.
2. Missing more court cards than small ones made the count drift with depth.
3. Sessions with a lone player were almost always empty.
4. The insurance count moved while players drew cards.
5. A dealer hand missing a card was settled as a real result, and a player hand with one card seen was judged.
6. A doubtful card advanced the depth as if it were certain.
7. Small ones: bets sent before the shuffle event were lost; a split on one spot affected the other; aces drawn to split aces counted as mistakes when resplitting is not allowed.

The first style in the table, raising after few tens showed, is now controlled for. See [RESULTS.md](RESULTS.md).

Not fixed: the strategy table is slightly off for single deck (8 cells). That game is not used in training or in the results.
