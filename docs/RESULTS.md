# Results, version 0.8

23 December 2026. **Everything here is simulated unless it says otherwise.** The final test used 148,800 sessions that were not used to build the detector or set its alert lines. They come from the same simulator, so real players will be harder.

## In short

- **90% of solo counters are caught, and 1.1% of ordinary sessions set off a false alarm.** A session is 60 to 400 rounds.
- **The main known false alarm is a player who bets on recent cards: 15% are flagged.** They are 2% of the simulated ordinary players, which is a guess. If they are more common, the 1.1% rises. In two-deck games 28% of them are flagged, against 11% in shoe games.
- **Card reading mistakes now cost far less.** With every ten read as a seven, 85% are still caught. Version 0.7 caught 21%.
- At the stricter "strong evidence" line, 80% are caught with 0.09% false alarms.
- Open counters (1-4, 1-8, 1-12 spreads) are caught 96% to 98% of the time. The typical one is flagged after 35 to 40 hands.
- **100% is not reachable.** A counter who leaves early, or never sees a good count, has done nothing to notice.
- **Most alerts could still be wrong.** If 1 player in 200 counts (no source gives the real share), about 3 in 10 alerts would be right, and about 9 in 10 at the strong line. A person has to review them.
- **The 1.1% is per visit.** Regulars collect false alarms if every visit is judged alone. The case file below fixes most of that.

![Counters caught by hands played](../results/hands_to_catch.png)

## The score

| Evidence | What it asks | Weight |
|---|---|---|
| Bets | Does each bet follow the count, given the bet before? | 0.96 |
| Money | Is more money out when the count is good? | 0.69 |
| Presence | Does the player join and leave with the count? | 0.47 |
| Decisions | Do insurance and close plays, such as 16 against a 10, follow the count? | 0.34 |
| Mistakes | How many basic strategy mistakes, per 10 decisions? | -2.73 |

The total an alert needs falls as more rounds are watched: early luck is common, and a match that lasts is not.

## What changed from version 0.7

The weights and alert lines are the same. What changed is what happens when cards are read wrongly. Two facts about the game do the work, and neither needs a second camera or a person checking.

**The deck check.** A shuffled shoe holds the same number of every rank. Six decks have 24 aces, so a camera that reports 32 is wrong. When a rank is more than 4 standard deviations from its share, the surplus is taken as reading faults, the count is corrected, and every earlier round is worked out again.

**The dealer check.** A dealer has no choices. A dealer who seems to stop on 15 or draw on 18 is a card read wrongly. That measures the camera at no cost, and it shows how many of a player's "mistakes" the camera invented. Those are forgiven, down to a floor, because a poor camera cannot show that someone makes no mistakes.

The same sessions, scored by both versions:

| Reading fault | Caught, 0.7 | Caught, 0.8 | False alarms, 0.7 | False alarms, 0.8 |
|---|---|---|---|---|
| Every ten read as a seven | 21% | **85%** | 0.3% | 0.7% |
| Half the sixes read as eights | 58% | **84%** | 0.2% | 0.5% |
| Half the aces counted twice | 73% | **88%** | 0.7% | 1.3% |
| 10% of cards wrong or missed | 70% | **79%** | 0.3% | 0.7% |
| Worst case: 10% wrong or missed, court cards most, and 10% of bets wrong | 64% | **72%** | 0.2% | 0.7% |

Tens read as sevens is the hardest case tried, and probably rare: it was seen on a drawn deck that prints "T" where most decks print "10".

False alarms rise towards the 1% the lines are set for. The old version flagged few people on a bad feed because it flagged few people at all.

A separate attack test, written without sight of the fix, went from 59% to 77% caught on faulty feeds, with no more ordinary players flagged.

**Real reader output.** On drawn video of the hardest card design, the counter missed by version 0.7 (score 59) is now flagged (81). Every player flagged on drawn video also scored 78 or more on the true cards. On the one real table video the score is still far below the line, and the program now says that it cannot judge that feed.

**It says when it cannot judge.** If the dealer or a player's own cards contradict the play in more than 12% of rounds, a low score is shown as "cannot judge" and never as "no sign". The same happens when a shuffle was missed or the number of decks is wrong, and scoring stops until the next shuffle. In 3,240 perfectly read sessions this never appeared.

Known gaps:

- When only the player's own cards are misread, and none are missed, 20% wrong still clears about half of plain counters after 60 rounds.
- A fault that changes direction during a session is not corrected well. The attack test caught 24% on six decks.
- The dealer check needs the right house rules, such as whether the dealer hits soft 17.

## What changed from version 0.5

**The score was cut from 24 inputs to 5.** Inputs were removed one at a time on development sessions. Many said the same thing twice. Each of the five that remain costs 1 to 11 points of catch rate when removed.

| Development sessions, same 1% false alarm rate | 24 inputs | 5 inputs |
|---|---|---|
| Solo counters caught | 88.7% | 86.6% |
| Every disguise at once | 61% | 50% |
| Recent-card bettors wrongly flagged | 15% | 11% |

Half of these sessions had camera errors, so the catch rates are lower than in the final test.

**The price is disguised counters.** In the separate test, five profitable disguises fell from 43% to 68% caught at 200 rounds to 30% to 58%.

**The second-opinion network no longer raises alerts.** It marks players "review first" once their score is worth watching. Counting those marks, 93% of solo counters are noticed instead of 90%, and 1.2% of ordinary sessions instead of 1.1%. The five disguises reach 57% to 74%. This only helps if someone looks at the marks.

**The alert line is now set on perfect camera feeds.** Before, half the sessions behind it had camera errors, which hide false alarms. The first version of this score gave 1.4% false alarms on clean feeds because of that.

## What it fails to catch

| Player | Alerted | Alerted or "review first" | Why |
|---|---|---|---|
| Profitable disguises, about 100 rounds | 7% to 18% (separate test) | 17% to 29% | Too few hands |
| The same, about 200 rounds | 30% to 58% (separate test) | 57% to 74% | |
| Counter using every disguise at once, small spread | 17% to 20% (separate test) | 46% to 62% | Raises only after wins, never more than doubles, opens high, bets at random one round in five |
| Ace-Five count | 11% (separate test) | 26% | Follows only two ranks |
| Back-counter who enters at +3 and leaves | 38% (separate test) | 55% | Very few hands to judge |
| Back-counters in general | 70% | 78% | Same |
| Team big player (secondary target) | 46% | 61% | Bets flat; only the timing of entry shows |

**The gap that matters is the disguised counter on a short visit.** The heaviest disguises at small spreads lose money, so missing them costs the casino little. The best profitable ones keep about half of an open counter's earnings.

"Separate test" means a second simulator, written independently to attack this detector. There, 0.18% of 18,800 ordinary sessions were flagged, and 2.2% of 6,900 sessions by people who bet on recent cards.

## Several visits by the same person

The case file adds up evidence each time a person returns. 2,400 simulated people made 20 visits each, of 40 to 130 rounds.

| Ever flagged after | 1 visit | 5 | 10 | 20 |
|---|---|---|---|---|
| **Case file, ordinary people** | 0.1% | 0.4% | 0.4% | **0.4%** (0.2-0.8) |
| Score on each visit alone, ordinary people | 0.1% | 0.8% | 1.7% | 3.1% (2.4-3.9) |
| Case file, cover-bet counter | 42% | 87% | 93% | 100% |
| Case file, every disguise at once | 13% | 53% | 82% | 94% |
| Case file, back-counter | 20% | 58% | 75% | 98% |

Judging each visit alone catches slightly fewer (84% to 100% after 20 visits), and flags roughly eight times as many ordinary people. At the case file's stricter line, 0.1% of ordinary people are ever flagged, and it catches 82% to 100% after 20 visits.

It works only if the casino recognises the person on return. Someone with a new id each visit starts again from nothing. Each counter figure rests on 100 people, so it can be off by up to 10 points.

## What the camera must achieve

![Counters caught against reading errors](../results/reading_errors.png)

Reading errors mostly cost catches. False alarms stayed between 0.6% and 1.6%, on about 2,500 sessions each. With 2% to 5% of cards wrong or missed, the catch rate is 84% to 89% instead of 90%. In the worst case tried it is 72%. The chance error on each false alarm figure is about 0.4 points.

These runs assume every action is read correctly, and that every shuffle is seen. A missed shuffle raises a warning and stops the scoring.

## Real play

- **One practice shoe with a known counter**, typed in from video: 40 rounds, flagged at hand 31, final score 99. With the insurance bets removed the score peaks at 71, which is "watch, review first" and not an alert. The detector was not changed after seeing it.
- 305 sessions of real dice bets by 133 people, laid over simulated blackjack shoes: 0.2% flagged, or about 1% of sessions over 60 rounds. This was measured on version 0.4's score.
- 58 real online blackjack hands from one player: no alert, on an earlier version.

That is far too little to know how it does on a casino floor.

# Full tables

### False alarms, ordinary players, sessions of 60 to 400 rounds

- Alert line: 1.09% (1.00-1.18) of 48,000 sessions
- Alerted, or marked 'review first' by the second opinion: 1.18% (1.09-1.28)
- Strong evidence line: 0.09% (0.07-0.13)

| Ordinary type | Sessions | Alerted | Alerted or 'review first' |
|---|---|---|---|
| card memory | 919 | 16.3% (14-19) | 18.7% (16-21) |
| dalembert | 1,338 | 0.75% (0.41-1.37) | 0.82% (0.46-1.47) |
| doubler | 1,772 | 0.68% (0.39-1.18) | 0.73% (0.43-1.25) |
| erratic | 2,237 | 0.76% (0.48-1.21) | 0.76% (0.48-1.21) |
| flat | 12,718 | 0.61% (0.48-0.76) | 0.61% (0.49-0.76) |
| hunch | 4,584 | 1.13% (0.87-1.48) | 1.20% (0.92-1.56) |
| late shoe | 1,401 | 0.29% (0.11-0.73) | 0.29% (0.11-0.73) |
| loss chaser | 3,537 | 1.05% (0.76-1.44) | 1.13% (0.83-1.54) |
| martingale | 1,795 | 0.61% (0.34-1.09) | 0.61% (0.34-1.09) |
| oscar | 889 | 0.67% (0.31-1.46) | 0.67% (0.31-1.46) |
| paroli | 1,409 | 0.71% (0.39-1.30) | 0.71% (0.39-1.30) |
| random | 5,327 | 0.94% (0.71-1.24) | 1.03% (0.79-1.34) |
| shoe profit | 1,829 | 0.93% (0.58-1.48) | 1.09% (0.71-1.68) |
| tens due | 930 | 0.54% (0.23-1.25) | 0.86% (0.44-1.69) |
| tilter | 1,843 | 0.54% (0.29-1.00) | 0.54% (0.29-1.00) |
| win presser | 5,472 | 0.99% (0.76-1.29) | 1.02% (0.79-1.33) |
| stress: copies a counter's bets from another shoe | 3,000 | 0.87% (0.59-1.27) | 1.40% (1.04-1.89) |
| card memory, larger sample | 1,000 | 13.5% (12-16) | 16.2% (14-19) |

### Caught in a typical session (60 to 400 rounds, perfect camera)

| Player | Alerted | Alerted or 'review first' | Strong line (0.1%) | 2009 method at 1% |
|---|---|---|---|---|
| Counter, 1-4 spread | 95.8% (95-97) | 97.3% (96-98) | 90.5% (89-92) | 23.3% (21-26) |
| Counter, 1-8 spread | 97.0% (96-98) | 98.1% (97-99) | 92.0% (90-93) | 16.2% (14-18) |
| Counter, 1-12 spread | 97.9% (97-99) | 98.6% (98-99) | 94.4% (93-96) | 16.7% (15-19) |
| Counter with cover bets | 88.8% (87-90) | 94.4% (93-96) | 73.8% (71-76) | 3.9% (3-5) |
| Back-counter (plays good counts only) | 69.5% (67-72) | 78.2% (76-80) | 49.8% (47-53) | 9.2% (8-11) |
| Counter, other systems (KO, Zen...) | 91.2% (89-93) | 93.5% (92-95) | 77.8% (75-80) | 12.9% (11-15) |
| Team big player (secondary) | 45.6% (43-48) | 60.5% (58-63) | 23.7% (21-26) | 0.33% (0.13-0.85) |
| **All solo types, equal weight** | **90.0% (89-91)** | **93.3% (93-94)** | **79.7% (79-81)** | 13.7% (13-15) |
| Stress: every disguise at once, no index plays | 57.7% (55-61) | 74.2% (71-77) | 22.0% (20-25) | 1.10% (0.62-1.96) |

### Hands needed (500-round sessions)

| Player | Median hands to alert | by 50 | by 100 | by 200 | by 400 |
|---|---|---|---|---|---|
| Counter, 1-4 spread | 38 | 70% | 95% | 100% | 100% |
| Counter, 1-8 spread | 37 | 73% | 93% | 99% | 100% |
| Counter, 1-12 spread | 36 | 75% | 96% | 100% | 100% |
| Counter with cover bets | 50 | 51% | 83% | 96% | 100% |
| Back-counter (plays good counts only) | 21 | 89% | 95% | 95% | 95% |
| Counter, other systems (KO, Zen...) | 47 | 57% | 88% | 96% | 99% |

Hands are hands the player bet on. Back-counters play few, so their table time is longer.

### Reading errors

Catch rate of solo counters / false alarm rate, thresholds unchanged.

| Cards wrong or missed | Bets right | 5% of bets wrong | 10% of bets wrong |
|---|---|---|---|
| 0% | 90% / 1.1% | 90% / 0.8% | 91% / 1.3% |
| 1% | 89% / 1.6% | 88% / 1.4% | 88% / 1.2% |
| 2% | 89% / 1.0% | 88% / 1.2% | 87% / 0.7% |
| 3% | 88% / 1.2% | 87% / 0.8% | 85% / 1.6% |
| 5% | 85% / 0.6% | 84% / 1.0% | 84% / 1.2% |

Worst case (5% missed, court cards twice as often, plus 5% misread, 10% of bets wrong): 72.3% (70-75) caught, 0.72% (0.46-1.14) false alarms.

### Faults that make the count drift

| Fault | Solo counters caught | False alarms |
|---|---|---|
| tens read as sevens | 84.9% (83-87) | 0.70% (0.48-1.01) |
| half the sixes read as eights | 84.4% (82-86) | 0.45% (0.28-0.71) |
| half the aces counted twice | 88.2% (86-90) | 1.32% (1.01-1.73) |
| 10% wrong or missed | 78.8% (76-81) | 0.73% (0.51-1.04) |

### By rules (all solo types)

| Rules | Caught |
|---|---|
| vegas_6d_s17 | 90.6% (88-92) |
| strip_6d_h17 | 88.8% (87-91) |
| vegas_6d_h17 | 88.1% (86-90) |
| favourable_6d_deep | 89.7% (88-91) |
| vegas_8d_h17 | 85.1% (83-87) |
| favourable_2d_s17 | 96.3% (95-97) |
| vegas_2d_h17 | 94.9% (93-96) |

### How many alerts would be right

| Counters among players | Alert line | Strong line |
|---|---|---|
| 1 in 50 (illustrative) | 63% | 95% |
| 1 in 200 (illustrative) | 29% | 81% |
| 1 in 1000 (illustrative) | 8% | 46% |
