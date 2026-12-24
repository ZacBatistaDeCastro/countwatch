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

On a hidden set of faulty feeds, version 0.8 went from 59% to 77% of counters caught, with no more ordinary players flagged.

## What still gets away

200 rounds with perfect card reading, unless noted. Scoring is the same from version 0.6 on such feeds.

| Player | Alert | Alert or "review first" |
|---|---|---|
| Open Hi-Lo counters, spreads 1-2 to 1-12 | 100% | 100% |
| Five disguises that still make money, 100 rounds | 7% to 18% | 17% to 29% |
| The same, 200 rounds | 30% to 58% | 57% to 74% |
| Every disguise at once, 1-4 spread (loses money) | 20% | 62% |
| Ace-Five count | 11% | 26% |
| Enters at +3, leaves the shoe when it drops | 38% | 55% |

- The best profitable disguises keep about half of an open counter's risk-adjusted earnings.
- When 20% of a player's own cards are misread, about half of plain counters are cleared.
- A camera fault that changes direction in the middle of a session is not corrected well.

## Who it wrongly flags

- 18,800 ordinary sessions: 0.18%.
- People who bet on recent cards: 2.2% of 6,900 sessions here. The main backtest has a slower, stronger version of this habit and flags about 15%.
- A friend who copies a counter's bets: 47%.
- Real dice bets by 133 people, laid over simulated shoes: 1 of 305 sessions, measured on version 0.3.

## Run it

```
pip install -r redteam/requirements.txt
python redteam/attack.py --sessions 200
```

It runs 31 kinds of counter and 30 kinds of ordinary player against the current model. With 200 sessions each, a figure can be off by up to 7 points. The tables above come from larger sets, including hidden ones that the build never saw. The scripts for the disguise search, the hidden sets and the faulty feeds are not in this repository.
