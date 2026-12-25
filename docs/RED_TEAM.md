# Attacking the detector

One side built the detector. The other tried to beat it, with its own simulator, written from the rules of blackjack and sharing no code with the first. Both sides were written with Claude in separate sessions, so they are not as independent as two teams of people. The two agreed on every count, bet and payout in 12,000 rounds, which rules out many coding mistakes.

**Everything here is simulated, apart from the dice bets noted below.** Both simulators use textbook counters, so agreement between them doesn't show how real counters behave.

## What each round changed

| Version | What the attack found | What changed |
|---|---|---|
| 0.3 | People betting on the last three rounds' cards were flagged 38% of the time | Each bet is now judged given the bet before it: 3% in version 0.4 |
| 0.3 | 260 random disguises were tried. The best that still made money were caught 41% to 60% of the time | Not solved. Repeat visits are now added up in a case file |
| 0.6 | Cutting the score from 24 numbers to 5 halved false alarms (0.34% to 0.18%), but those disguises fell from 43-68% to 30-58% caught at 200 rounds | Accepted. A neural network now marks some players "review first", which brings them back to 57-74% |
| 0.7.1 | When every ten was read as a seven, an open counter was caught 13% of the time instead of 100% on six decks | Two checks from the rules of the game itself: the deck check and the dealer check |
| 0.7.1 | Saving one visit ten times as it grew put 4% of ordinary people at alert | Recordings carry an id, so one visit counts once |
| 0.8 rc 1 | When no shuffle was ever seen, about 4% of ordinary players were flagged | Scoring stops until a shuffle is seen: 0 of 2,160 |
| 1.2 | The best profitable disguises were still caught only 7% to 18% of the time in 100 rounds | Two numbers joined the score, which ask whether any strategy that makes money explains the bets. Two more followed, for bursts and for bets on recent cards |

On a hidden set of faulty feeds, version 0.8 went from 59% to 77% of counters caught, with no more ordinary players flagged.

## What still gets away

The current score, with perfect card reading. `python scripts/figures.py` measures these figures again.

| Player | Alert by round 100 | By round 200 | Alert or "review first" by round 200 |
|---|---|---|---|
| Open Hi-Lo counters, spreads 1-2 to 1-12 | <!--fig open_100-->98%<!--/fig--> | <!--fig open_200-->100%<!--/fig--> | <!--fig open_200_noticed-->100%<!--/fig--> |
| <!--fig disguises-->63<!--/fig--> random disguises that still make money | <!--fig disguise_100-->73%<!--/fig--> | <!--fig disguise_200-->94%<!--/fig--> | <!--fig disguise_200_noticed-->97%<!--/fig--> |
| Every disguise at once, 1-4 spread (loses money) | <!--fig cover4_100-->34%<!--/fig--> | <!--fig cover4_200-->74%<!--/fig--> | <!--fig cover4_200_noticed-->87%<!--/fig--> |
| Every disguise at once, 1-8 spread | <!--fig cover8_100-->20%<!--/fig--> | <!--fig cover8_200-->55%<!--/fig--> | <!--fig cover8_200_noticed-->78%<!--/fig--> |
| Ace-Five count | <!--fig ace_five_100-->18%<!--/fig--> | <!--fig ace_five_200-->30%<!--/fig--> | <!--fig ace_five_200_noticed-->40%<!--/fig--> |
| Enters at +3, leaves the shoe when it drops | <!--fig tc3_100-->22%<!--/fig--> | <!--fig tc3_200-->62%<!--/fig--> | <!--fig tc3_200_noticed-->66%<!--/fig--> |

The eight kinds that get away most often:

<!--fig attack_worst-->

| Kind of counter | Caught by round 200 |
|---|---|
| AceFive 1-8 | 30% |
| full cover 1-8 | 55% |
| enters tc3 leaves shoe | 62% |
| big player flat8 | 72% |
| full cover 1-4 | 74% |
| flat with deviations | 89% |
| wong in flat | 94% |
| evade big spread | 95% |

<!--/fig-->

- The random disguises were drawn after the first seven of the nine numbers were settled: 260 were tried, and these still earn at least a quarter of an open counter's risk-adjusted income. They are typical, not the hardest. The settings of the five hard ones in the table above were not kept, so those can't be tested again.
- A counter who bets big only in short bursts, and never lets the count change a play, is caught <!--fig burst_100-->41%<!--/fig--> of the time by 100 rounds and <!--fig burst_200-->81%<!--/fig--> by 200, in the first simulator.
- When 20% of a player's own cards are misread, about half of plain counters are cleared (version 0.8).
- A camera fault that changes direction in the middle of a session is not corrected well (version 0.8).

## Who it wrongly flags

- <!--fig attack_ordinary_n-->5,400<!--/fig--> ordinary sessions of 200 rounds: <!--fig attack_ordinary-->0.20%<!--/fig-->. The kinds flagged most: <!--fig attack_often-->press winning shoe 1.5%, random 1-12 1.0%, in and out 1.0%, perfect basic random 0.5%<!--/fig-->. With 200 sessions of each, these are rough.
- Four kinds of random bettor, <!--fig random_n-->4,000<!--/fig--> more sessions: <!--fig random_flagged-->0.2%<!--/fig--> flagged. Version 1.1 flagged 7 of 4,000 of the same kinds (0.2%).
- People who bet on recent cards: <!--fig attack_recent-->0.2%<!--/fig--> of <!--fig attack_recent_n-->600<!--/fig--> sessions here. The main backtest has a slower, stronger version of this habit and flags <!--fig memory_flagged-->4%<!--/fig-->.
- A friend who copies a counter's bets: 47%, measured on version 0.6.
- Real dice bets by 133 people, laid over simulated shoes: 1 of 305 sessions, measured on version 0.3.

## Run it

```
pip install -r redteam/requirements.txt
python redteam/attack.py --sessions 200
```

It runs 31 kinds of counter, the random disguises and 30 kinds of ordinary player against the current score. With 200 sessions each, a figure for one kind can be off by up to 7 points. The figures for older versions come from larger sets, including hidden ones that the build never saw. The scripts for the disguise search, the hidden sets and the faulty feeds are not in this repository.
