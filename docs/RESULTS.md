# Results

**Everything here is simulated unless it says otherwise.** `python scripts/figures.py` measures the figures again and writes them into this page. Where a figure is from an older version, the text says which. The final test has 148,800 sessions that were not used to build the detector or set its alert lines. These figures use <!--fig sessions-->73,200<!--/fig-->: <!--fig share-->every ordinary session, and 25% of the rest to save time<!--/fig-->. They come from the same simulator, so real players will be harder.

## In short

- **<!--fig solo_caught-->94%<!--/fig--> of solo counters are caught, and <!--fig false_alarms-->0.3%<!--/fig--> of ordinary sessions set off a false alarm.** A session is 60 to 400 rounds. On this page "caught", "flagged" and "alert" mean that the score crossed the alert line, whatever the alert is called afterwards.
- **The main known false alarm is a player who bets on recent cards: <!--fig memory_flagged-->4%<!--/fig--> are flagged.** They are 2% of the simulated ordinary players, which is a guess. If they are more common, the false alarm rate rises. In two-deck games <!--fig memory_two_deck-->17%<!--/fig--> of them are flagged, against <!--fig memory_shoe-->1%<!--/fig--> in shoe games.
- **Card reading mistakes cost little.** With every ten read as a seven, <!--fig tens_caught-->89%<!--/fig--> are still caught. Version 0.7 caught 21%.
- At the stricter "strong evidence" line, <!--fig solo_strong-->91%<!--/fig--> are caught with <!--fig false_strong-->0.06%<!--/fig--> false alarms.
- Open counters (1-4, 1-8, 1-12 spreads) are caught <!--fig open_caught-->97% to 99%<!--/fig--> of the time. The typical one is flagged after <!--fig open_hands-->26 to 30<!--/fig--> hands.
- **100% is not reachable.** A counter who leaves early, or never sees a good count, has done nothing to notice.
- **Many alerts could still be wrong.** If 1 player in 200 counts (no source gives the real share), about <!--fig right_200-->6 in 10<!--/fig--> alerts would be right, and about <!--fig right_200_strong-->9 in 10<!--/fig--> at the strong line. A person has to review them.
- **The false alarm rate is per visit.** Regulars collect false alarms if every visit is judged alone. The case file below fixes most of that.

![Counters caught by hands played](../results/hands_to_catch.png)

## The score

| Evidence | What it asks | Weight |
|---|---|---|
| Bets | Does each bet follow the count, given the bet before? | <!--fig weight_bets-->0.73<!--/fig--> |
| Money | Is more money out when the count is good? | <!--fig weight_money-->0.54<!--/fig--> |
| Presence | Does the player join and leave with the count? Counts towards an alert only while the moments of joining and leaving agree | <!--fig weight_presence-->0.68<!--/fig--> |
| Decisions | Do insurance and close plays, such as 16 against a 10, follow the count? | <!--fig weight_decisions-->0.27<!--/fig--> |
| Mistakes | How many basic strategy mistakes, per 10 decisions? | <!--fig weight_mistakes-->-3.5<!--/fig--> |
| Strategy | Does one of 240 strategies that make money fit the bets better on this count than on phantom counts? | <!--fig weight_strategy-->0.34<!--/fig--> |
| Rival | Does it beat the best innocent explanation: luck, habit, or a hunch about recent cards? | <!--fig weight_rival-->0.24<!--/fig--> |
| Recent | Do the last few rounds' cards explain the bets just as well? Only counts against, and fades when the bets also follow older cards or the plays follow the count | <!--fig weight_recent-->0.40<!--/fig--> |
| Moments | Do the rounds where the player raises, sits down or leaves follow the count? Never counts against anyone | <!--fig weight_moments-->0.50<!--/fig--> |

The last four are new. A counter can hide, but the disguise must still leave a profit, and that limits how the bets can move.

The total an alert needs falls as more rounds are watched: early luck is common, and a match that lasts is not.

## What the alerts are called

An alert is named after what the counting is worth: ALERT if it is more likely than not to beat the house, watch if it is too early to say, note if it doesn't. The names change nothing in the other figures here. Share of all sessions in the backtest:

| | Over the alert line | Named ALERT at some point | At the end: ALERT | watch | note |
|---|---|---|---|---|---|
| Six types of solo counter | <!--fig solo_over-->94%<!--/fig--> | <!--fig solo_full-->90%<!--/fig--> | <!--fig solo_alert-->87%<!--/fig--> | <!--fig solo_watch-->6%<!--/fig--> | <!--fig solo_note-->2%<!--/fig--> |
| Ordinary players | <!--fig ordinary_over-->0.34%<!--/fig--> | <!--fig ordinary_full-->0.20%<!--/fig--> | <!--fig ordinary_alert-->0.05%<!--/fig--> | <!--fig ordinary_watch-->0.09%<!--/fig--> | <!--fig ordinary_note-->0.19%<!--/fig--> |

## When cards are read wrongly

Two facts about the game do the work, and neither needs a second camera or a person checking.

**The deck check.** A shuffled shoe holds the same number of every rank. Six decks have 24 aces, so a camera that reports 32 is wrong. When a rank is more than 4 standard deviations from its share, the surplus is taken as reading faults, the count is corrected, and every earlier round is worked out again.

**The dealer check.** A dealer has no choices. A dealer who seems to stop on 15 or draw on 18 is a card read wrongly. That measures the camera at no cost, and it shows how many of a player's "mistakes" the camera invented. Those are forgiven, down to a floor, because a poor camera cannot show that someone makes no mistakes.

Version 0.7 had neither check:

| Reading fault | Caught, 0.7 | Caught, now | False alarms, 0.7 | False alarms, now |
|---|---|---|---|---|
| Every ten read as a seven | 21% | **<!--fig tens_caught-->89%<!--/fig-->** | 0.3% | <!--fig tens_false-->0.1%<!--/fig--> |
| Half the sixes read as eights | 58% | **<!--fig sixes_caught-->89%<!--/fig-->** | 0.2% | <!--fig sixes_false-->0.3%<!--/fig--> |
| Half the aces counted twice | 73% | **<!--fig aces_caught-->93%<!--/fig-->** | 0.7% | <!--fig aces_false-->0.1%<!--/fig--> |
| 10% of cards wrong or missed | 70% | **<!--fig tenth_caught-->82%<!--/fig-->** | 0.3% | <!--fig tenth_false-->0.7%<!--/fig--> |
| Worst case: 10% wrong or missed, court cards most, and 10% of bets wrong | 64% | **<!--fig worst_caught-->79%<!--/fig-->** | 0.2% | <!--fig worst_false-->0.8%<!--/fig--> |

The score has changed since as well, so not all of the difference is the checks. Tens read as sevens is probably rare: it was seen on a drawn deck that prints "T" where most decks print "10".

A separate attack test, written without sight of the checks, went from 59% to 77% caught on faulty feeds when version 0.8 added them, with no more ordinary players flagged.

**It says when it cannot judge.** If the dealer or a player's own cards contradict the play in more than 12% of rounds, a low score is shown as "cannot judge" and never as "no sign". The same happens when a shuffle was missed or the number of decks is wrong, and scoring stops until the next shuffle. In 3,240 perfectly read sessions this never appeared (version 0.8).

Known gaps, measured on version 0.8:

- When only the player's own cards are misread, and none are missed, 20% wrong still clears about half of plain counters after 60 rounds.
- A fault that changes direction during a session is not corrected well. The attack test caught 24% on six decks.
- The dealer check needs the right house rules, such as whether the dealer hits soft 17.

## How the score got here

Figures in this section are from the versions named.

**Version 0.6 cut the score from 24 inputs to 5.** Inputs were removed one at a time on development sessions, half of them with camera errors. Many said the same thing twice.

| Development sessions, same 1% false alarm rate | 24 inputs | 5 inputs |
|---|---|---|
| Solo counters caught | 88.7% | 86.6% |
| Every disguise at once | 61% | 50% |
| Recent-card bettors wrongly flagged | 15% | 11% |

The price was disguised counters: in the separate test, five profitable disguises fell from 43% to 68% caught at 200 rounds to 30% to 58%.

**The second-opinion network stopped raising alerts** in the same version. It marks players "review first" once their score is worth watching. Counting those marks, <!--fig solo_noticed-->96%<!--/fig--> of solo counters are now noticed instead of <!--fig solo_caught-->94%<!--/fig-->, and <!--fig false_noticed-->0.41%<!--/fig--> of ordinary sessions instead of <!--fig false_exact-->0.34%<!--/fig-->. This only helps if someone looks at the marks.

**The alert line is set on perfect camera feeds.** Camera errors hide false alarms, so a line set with them would be too low on a clean feed.

**Version 1.2 added the last four rows of the score.** Strategy and Rival win back disguised counters, Moments those who bet in bursts or come and go. Recent keeps people who bet on the last few cards from being taken for counters.

## What it fails to catch

| Player | Alerted | Alerted or "review first" | Why |
|---|---|---|---|
| Random disguises that make money, 100 rounds (separate test) | <!--fig disguise_100-->73%<!--/fig--> | <!--fig disguise_100_noticed-->80%<!--/fig--> | Too few hands |
| The same, 200 rounds | <!--fig disguise_200-->94%<!--/fig--> | <!--fig disguise_200_noticed-->97%<!--/fig--> | |
| Counter using every disguise at once, 200 rounds (separate test) | <!--fig cover_200-->55% to 74%<!--/fig--> | <!--fig cover_200_noticed-->78% to 87%<!--/fig--> | Raises only after wins, never more than doubles, opens high, bets at random one round in five |
| Ace-Five count (separate test) | <!--fig ace_five_200-->30%<!--/fig--> | <!--fig ace_five_200_noticed-->40%<!--/fig--> | Follows only two ranks |
| Back-counter who enters at +3 and leaves (separate test) | <!--fig tc3_200-->62%<!--/fig--> | <!--fig tc3_200_noticed-->66%<!--/fig--> | Very few hands to judge |
| Back-counters in general | <!--fig back_caught-->84%<!--/fig--> | <!--fig back_noticed-->87%<!--/fig--> | Same |
| Team big player (secondary target) | <!--fig team_caught-->75%<!--/fig--> | <!--fig team_noticed-->76%<!--/fig--> | Bets flat; only the timing of entry shows |

"Separate test" means a second simulator, written independently to attack this detector ([RED_TEAM.md](RED_TEAM.md)). There, <!--fig attack_ordinary-->0.20%<!--/fig--> of <!--fig attack_ordinary_n-->5,400<!--/fig--> ordinary sessions were flagged, and <!--fig attack_recent-->0.2%<!--/fig--> of <!--fig attack_recent_n-->600<!--/fig--> sessions by people who bet on recent cards.

The <!--fig disguises-->63<!--/fig--> disguises were drawn at random, after the first seven of the nine numbers were settled, and kept if they still made money. They are typical disguises, not the best ones. Earlier versions were also tested on five hand-picked hard ones, whose settings were not kept, so that figure cannot be repeated: version 0.8 caught 7% to 18% of them in 100 rounds.

**A counter who bets big only in short bursts is harder to catch than those random disguises:** the smallest bet, then 3 to 7 rounds at one large size, started at a good count and finished whatever happens, with no count-based plays. Of <!--fig burst_n-->1,000<!--/fig--> such sessions, <!--fig burst_100-->41%<!--/fig--> are caught by 100 rounds and <!--fig burst_200-->81%<!--/fig--> by 200 (`scripts/burst_sim.py`).

The heaviest disguises at small spreads lose money, so missing them costs the casino little.

## Several visits by the same person

The case file adds up evidence each time a person returns. <!--fig case_people-->2,400<!--/fig--> simulated people made 20 visits each, of 40 to 130 rounds.

<!--fig case_table-->

| Ever flagged after | 1 visit | 5 visits | 10 visits | 20 visits |
|---|---|---|---|---|
| **Case file, ordinary people** | 0.1% | 0.4% | 0.4% | 0.4% |
| Score on each visit alone, ordinary people | 0.1% | 0.7% | 0.9% | 1.6% |
| Case file, cover-bet counter | 42% | 87% | 93% | 100% |
| Case file, every disguise at once | 13% | 53% | 82% | 94% |
| Case file, back-counter | 20% | 58% | 75% | 98% |

<!--/fig-->

Judging each visit alone catches <!--fig case_alone_caught-->93% to 100%<!--/fig--> of those three kinds after 20 visits, but flags <!--fig case_alone-->1.6%<!--/fig--> of ordinary people instead of <!--fig case_ordinary-->0.4%<!--/fig-->. At the case file's stricter line, <!--fig case_strict-->0.1%<!--/fig--> of ordinary people are ever flagged, and it catches <!--fig case_strict_caught-->82% to 97%<!--/fig--> after 20 visits.

It works only if the casino recognises the person on return. Someone with a new id each visit starts again from nothing. Each counter figure rests on 100 people, so it can be off by up to 10 points.

## What the camera must achieve

![Counters caught against reading errors](../results/reading_errors.png)

Reading errors mostly cost catches. False alarms were <!--fig errors_false-->0.1% to 1.1%<!--/fig-->, on <!--fig errors_n-->625 to 1,000<!--/fig--> sessions each. With 2% to 5% of cards wrong or missed, the catch rate is <!--fig errors_caught-->88% to 94%<!--/fig--> instead of <!--fig solo_caught-->94%<!--/fig-->. In the worst case tried it is <!--fig worst_caught-->79%<!--/fig-->. The chance error on each false alarm figure is about <!--fig errors_chance-->0.8<!--/fig--> points.

These runs assume every action is read correctly, and that every shuffle is seen. A missed shuffle raises a warning and stops the scoring.

## Real play

- **One practice shoe with a known counter**, typed in from video: 40 rounds, flagged at hand 29, final score 99.9. With the insurance bets removed it is flagged at hand 29 too and ends on 94. Version 1.1 missed it then, with a score of 71. The score was not tuned on this shoe.
- 305 sessions of real dice bets by 133 people, laid over simulated blackjack shoes: 1 flagged, on version 0.3.
- **Two practice films with the table set up, after the program was improved on them:** 70 rounds and 49 rounds, one counter in each, played live with nothing typed in. **Both counters were flagged**, at hands 20 and 23, with final scores of 100. In the first the two ordinary players were judged to the end and stayed at 0. In the second the program said it couldn't judge any of the other four. This says what it can do on a table it knows, not on new hands.
- **A table it knew, with new hands:** 22 rounds, one counter on two seats. **Missed**, with scores of 7 and 0.2, against 88 and 68 typed in. 1 card wrong of 289, but only 9 of the counter's 44 bets were read exactly and for sure. By the end it said it couldn't judge anyone.
- **A new table with five players, read by the camera the first time it saw it:** 22 rounds, nobody known to count. Nobody was flagged, but the program said it couldn't judge any of them: 21 of 110 bets were read right and for sure.
- **Two practice films read by the camera, each the first time it saw them:** 49 rounds and 32 rounds, one counter in each. **Both counters were missed**, with scores of 5 and of 0.1 and 2.5. Typed in, the same two games give 100 and 99.7. The [README](../README.md#on-film) has the table and the reasons.
- 58 real online blackjack hands from one player: no alert, on an earlier version.

That is far too little to know how it does on a casino floor.

# Full tables

<!--fig tables-->

### False alarms, ordinary players, sessions of 60 to 400 rounds

- Alert line: 0.34% (0.29-0.40) of 48,000 sessions
- Alerted, or marked 'review first' by the second opinion: 0.41% (0.36-0.47)
- Strong evidence line: 0.06% (0.04-0.09)

| Ordinary type | Sessions | Alerted | Alerted or 'review first' |
|---|---|---|---|
| card memory | 919 | 4.5% (3-6) | 6.0% (5-8) |
| dalembert | 1,338 | 0.22% (0.08-0.66) | 0.30% (0.12-0.77) |
| doubler | 1,772 | 0.34% (0.16-0.74) | 0.40% (0.19-0.81) |
| erratic | 2,237 | 0.27% (0.12-0.58) | 0.36% (0.18-0.70) |
| flat | 12,718 | 0.06% (0.03-0.12) | 0.08% (0.04-0.14) |
| hunch | 4,584 | 0.48% (0.32-0.73) | 0.61% (0.42-0.88) |
| late shoe | 1,401 | 0.29% (0.11-0.73) | 0.29% (0.11-0.73) |
| loss chaser | 3,537 | 0.14% (0.06-0.33) | 0.17% (0.08-0.37) |
| martingale | 1,795 | 0.22% (0.09-0.57) | 0.22% (0.09-0.57) |
| oscar | 889 | 0.11% (0.02-0.63) | 0.11% (0.02-0.63) |
| paroli | 1,409 | 0.07% (0.01-0.40) | 0.07% (0.01-0.40) |
| random | 5,327 | 0.39% (0.26-0.60) | 0.45% (0.30-0.67) |
| shoe profit | 1,829 | 1.31% (0.88-1.95) | 1.53% (1.06-2.20) |
| tens due | 930 | 0.43% (0.17-1.10) | 0.43% (0.17-1.10) |
| tilter | 1,843 | 0.11% (0.03-0.39) | 0.11% (0.03-0.39) |
| win presser | 5,472 | 0.20% (0.11-0.36) | 0.22% (0.13-0.38) |
| stress: copies a counter's bets from another shoe | 750 | 3.2% (2-5) | 3.6% (2-5) |
| card memory, larger sample | 250 | 3.6% (2-7) | 4.0% (2-7) |

### Caught in a typical session (60 to 400 rounds, perfect camera)

| Player | Alerted | Alerted or 'review first' | Strong line (0.1%) | 2009 method at 1% |
|---|---|---|---|---|
| Counter, 1-4 spread | 97.3% (95-99) | 97.7% (95-99) | 96.0% (93-98) | 25.7% (21-31) |
| Counter, 1-8 spread | 98.0% (96-99) | 98.3% (96-99) | 96.7% (94-98) | 18.7% (15-23) |
| Counter, 1-12 spread | 99.0% (97-100) | 99.3% (98-100) | 98.3% (96-99) | 19.3% (15-24) |
| Counter with cover bets | 92.3% (89-95) | 96.0% (93-98) | 87.3% (83-91) | 3.3% (2-6) |
| Back-counter (plays good counts only) | 84.3% (80-88) | 87.0% (83-90) | 78.0% (73-82) | 9.0% (6-13) |
| Counter, other systems (KO, Zen...) | 93.3% (90-96) | 95.3% (92-97) | 90.7% (87-93) | 11.7% (9-16) |
| Team big player (secondary) | 74.7% (69-79) | 76.0% (71-80) | 64.0% (58-69) | 0.33% (0.06-1.86) |
| **All solo types, equal weight** | **94.1% (93-95)** | **95.6% (95-96)** | **91.2% (90-92)** | 14.6% (13-16) |
| Stress: every disguise at once, no index plays | 76.4% (71-81) | 82.0% (77-86) | 65.6% (60-71) | 1.20% (0.41-3.47) |

### Hands needed (500-round sessions)

| Player | Median hands to alert | by 50 | by 100 | by 200 | by 400 |
|---|---|---|---|---|---|
| Counter, 1-4 spread | 30 | 82% | 96% | 100% | 100% |
| Counter, 1-8 spread | 29 | 86% | 96% | 100% | 100% |
| Counter, 1-12 spread | 26 | 88% | 98% | 100% | 100% |
| Counter with cover bets | 41 | 62% | 88% | 96% | 100% |
| Back-counter (plays good counts only) | 12 | 100% | 100% | 100% | 100% |
| Counter, other systems (KO, Zen...) | 40 | 65% | 88% | 98% | 99% |

Hands are hands the player bet on. Back-counters play few, so their table time is longer.

### Reading errors

Catch rate of solo counters / false alarm rate, thresholds unchanged.

| Cards wrong or missed | Bets right | 5% of bets wrong | 10% of bets wrong |
|---|---|---|---|
| 0% | 94% / 0.3% | 95% / 0.2% | 93% / 0.3% |
| 1% | 93% / 1.1% | 92% / 0.6% | 93% / 0.5% |
| 2% | 94% / 0.6% | 93% / 0.3% | 92% / 0.6% |
| 3% | 92% / 0.6% | 92% / 0.2% | 92% / 0.5% |
| 5% | 91% / 0.2% | 92% / 0.2% | 88% / 0.2% |

Worst case (5% missed, court cards twice as often, plus 5% misread, 10% of bets wrong): 79.3% (74-84) caught, 0.80% (0.34-1.86) false alarms.

### Faults that make the count drift

| Fault | Solo counters caught | False alarms |
|---|---|---|
| tens read as sevens | 88.7% (85-92) | 0.10% (0.02-0.56) |
| half the sixes read as eights | 89.3% (85-92) | 0.30% (0.10-0.88) |
| half the aces counted twice | 93.0% (90-95) | 0.10% (0.02-0.56) |
| 10% wrong or missed | 81.7% (77-86) | 0.70% (0.34-1.44) |

### By rules (all solo types)

| Rules | Caught |
|---|---|
| vegas_6d_s17 | 94.7% (91-97) |
| strip_6d_h17 | 92.4% (88-95) |
| vegas_6d_h17 | 93.3% (89-96) |
| favourable_6d_deep | 92.4% (88-95) |
| vegas_8d_h17 | 88.9% (84-92) |
| favourable_2d_s17 | 97.8% (95-99) |
| vegas_2d_h17 | 98.2% (96-99) |

### How many alerts would be right

| Counters among players | Alert line | Strong line |
|---|---|---|
| 1 in 50 (illustrative) | 85% | 97% |
| 1 in 200 (illustrative) | 58% | 88% |
| 1 in 1000 (illustrative) | 22% | 59% |

<!--/fig-->
