# Countwatch

**Software for the casino's side of the table. It follows the blackjack count, compares it with every player's bets, and tells surveillance who looks like a card counter, and why.** A person then decides.

**Where it stands: strong on a table it was tuned for, not reliable on a new one yet.** "Tuned for" means two films of real games that the program was improved on. There the camera alone flagged the counter in both, live. Nobody else was flagged, but only the first film shows much by that: it judged both ordinary players to the end there, and none of the four in the second. On films it read for the first time it has missed all three counters it was tested on. Nobody was wrongly flagged in those, but in the two latest it couldn't judge any player by the end. It reads the cards well almost everywhere. The bets are the weak part. The scoring itself works on simulated games and on games typed in by hand. No real counter in a real casino has been tested. [All results](#results)

Low cards leaving the deck help the player, and high cards leaving help the casino. A counter keeps a running tally of both, the *count*, and bets more when it is high. Nobody can see that tally. They can see the bets. Casinos deal from a *shoe* of up to eight decks, so what matters is the *true count*: the count divided by the decks still to come. At +2 or more the odds usually favour the player.

![Film of a real blackjack table with boxes round every card and chip. The count moves beside it, and player P2 sets off an alert at round 20](docs/demo.gif)

This is a real six-deck practice game, dealt by hand and filmed by [A1 Blackjack](https://www.youtube.com/watch?v=oKguZPl6oO0). P2 is counting cards. P1 and P3 bet the same every time. Every box, name and confidence is what the camera reader saw, mistakes included, and no card or bet is typed in. P2 is flagged at round 20, about 11 minutes into the game, and ends on 100. P1 and P3 end on 0.

The table was set up beforehand and the program was improved on this same film, so this shows it on a table it knows. The misses on new tables are [below](#on-film).

**[Play the demo in your browser](https://zacbatistadecastro.github.io/countwatch/)**, two minutes. It says which rounds it skips, but the count and the scores cover all 70. There is also a [drawn game](https://zacbatistadecastro.github.io/countwatch/drawn.html), a [hand of real cards](https://zacbatistadecastro.github.io/countwatch/real.html) and a [longer simulated game](https://zacbatistadecastro.github.io/countwatch/simulated.html) at a table of five. To run that last one from the code (Python 3.10 or later):

```
git clone https://github.com/ZacBatistaDeCastro/countwatch.git
cd countwatch
pip install -r requirements.txt
python -m countwatch demo
```

The drawn film has simulated players. The reader got all 319 cards and all 83 bets in it right, but it was trained on drawings of that same deck. P2 bets up to 500 and scores 1 when the alert comes. P3 has never bet more than 175 and is flagged. Big bets aren't the sign of a counter. Bets that follow the count are. In <!--fig demo_runs-->600<!--/fig--> simulated sessions like this one, the counter was flagged within <!--fig demo_rounds-->32<!--/fig--> rounds in <!--fig demo_caught-->76%<!--/fig-->. Of the other players, <!--fig demo_false-->0 of the 1,200<!--/fig--> were.

## Why I built this

I've always loved cards and magic. I'm not much of a gambler, but I got hooked on Steven Bridges' card counting videos, got bored one day, and wondered how the casino would catch him. This is my attempt to find out.

## Results

| | Caught (over the alert line) | Wrongly flagged (over the alert line) |
|---|---|---|
| **Simulated** players, sessions of 60 to 400 rounds, average of six types of solo counter | <!--fig solo_caught-->94%<!--/fig--> | <!--fig false_alarms-->0.3%<!--/fig--> |
| The same, at the stricter "strong evidence" line | <!--fig solo_strong-->91%<!--/fig--> | <!--fig false_strong-->0.06%<!--/fig--> |
| Named ALERT at some point, so more likely than not to beat the house ([what the names mean](#how-it-works)) | <!--fig solo_full-->90%<!--/fig--> | <!--fig ordinary_full-->0.20%<!--/fig--> |
| **Real sessions** with known answers | none yet | none yet |

### On film

**On a table it was set up and tuned for.** A steady camera, a known deck, known chips and a marked table map: that is what a casino would give it. With those, the camera alone catches the counter, live and at the film's own speed, with no card or bet typed in:

| | 3 seats, 70 rounds, 56 minutes | 5 seats, 49 rounds, 41 minutes |
|---|---|---|
| The counter's score (an alert needs 80) | **100, flagged at hand 20** | **100, flagged at hand 23** |
| The same with cards and bets typed in | 100, flagged at hand 20 | 100, flagged at hand 20 |
| Other players judged to the end | both, highest score 0.0 | **none of four**. From round 5 on it said "cannot judge" for each of them |
| The counter's bets read exactly | 66 of 70 | 43 of 49 |
| Cards read right | 791 of 792, and 4 that weren't there | 811 of 816, and 2 that weren't there |

Both are 1080p films of real six-deck games, staged by people teaching card counting. Nobody hides anything in them, and neither film is mine. The 3-seat film is the one at the top of this page. The demo is a second reading of it, made afterwards and not live, with the same alert: 67 of the counter's 70 bets right, 1 card missed and 1 that wasn't there. In the 5-seat film the bets of three players who never change theirs were often read 5 or 10 off and marked as unsure, which is why it couldn't judge them. So that nobody else was flagged there says nothing. **The program was improved on these very films, so this shows what it can do on a table it was tuned for, not how it does on hands it hasn't seen.** The next two tests are for that, and it failed both.

**First runs on new tables.** Each film is read once by a build that has never seen it, with no card or bet typed in and the build fixed beforehand. The table map, chip values and shuffles are given by hand. The result goes in this table whether it passed or failed.

| Film | Players | Result |
|---|---|---|
| Practice game, 5 seats, 49 rounds (24 December 2026). The film in the right-hand column above, before the program was improved on it | one counter, four who bet the same every time | **Failed.** The counter scored 5 and was missed |
| Double-deck game, 4 seats, 32 rounds (25 December 2026) | one counter, who also plays a second seat for six rounds, and one who plays by feel | **Failed.** The counter scored 0.1 and 2.5 and was missed. Nobody was wrongly flagged, but that says little: only 1 of 102 bets was read right, so hardly any hands were judged |
| Five players, 22 rounds, a new table (25 December 2026, the current version) | five who aren't thought to count, which nobody has confirmed | **Failed.** Nobody was flagged, but the program itself said it couldn't judge any of the five. Only 21 of 110 bets were read right and for sure. Cards were 13 mistakes in 355, or 3.7%, where the limit set beforehand was 3%. The count was off by up to 4 |

The first film's faults were cards cleared away quickly and misread plays, and those are fixed. The second film showed two more. Chip piles seen from steeply above are misread, which is still so: the newest version gets 369 of the film's 372 cards but only 7 of the counter's 38 bets, and still misses the counter. And the program stopped to wait for them, so it lost cards and whole rounds. That is fixed: it now finds all 32 rounds of the same film. With the cards and bets typed in, the same counter scores 99.7 and is flagged at hand 20.

In the third film, `autosetup` couldn't set the table up, so a person marked it, once for each of 13 camera positions. All 22 rounds were found and scores came 1.8 seconds after the cards were cleared, 9.7 at worst. While the program was being built, two of the AI agents working on it saw parts of this film's answers by accident. Nothing was changed because of it.

**A table it knows, with hands it hasn't seen.** This is the [intended use](#set-up-once-for-each-table). The program learned the table and its chips from the double-deck film above, saved them, and then read another film of the same table for the first time, live, on 25 December 2026. **Failed: the counter was missed.**

| | Result |
|---|---|
| Players | one counter on two seats and one other player on two seats, 22 rounds |
| The counter's score | 7 and 0.2. With the correct cards and bets typed in, 88 (an alert) and 68 |
| Players judged to the end | none of the four seats. It said "cannot judge" for the counter too, which still counts as a miss. An ordinary seat scored as high as the counter, also 7 |
| Cards | 1 mistake in 289, and all 22 rounds found |
| The counter's bets read exactly and for sure | 9 of 44 |
| Score on the page after the cards were cleared | 3.2 seconds at worst |

It is a small test: 22 hands, with bets of only $5 to $20. What it shows is that setting a table up beforehand is enough for the cards here, and not for the bets.

A counter who openly bets up to 8 times their smallest bet is typically flagged after <!--fig hands_1_8-->29<!--/fig--> simulated hands. Real players will be harder.

**What it misses:**

- **Disguised counters on short visits.** Of <!--fig disguises-->63<!--/fig--> random disguises that still make money, <!--fig disguise_100-->73%<!--/fig--> are caught within 100 rounds and <!--fig disguise_200-->94%<!--/fig--> within 200. Harder still are counters who bet big only in short bursts and never let the count change how they play: <!--fig burst_100-->41%<!--/fig--> and <!--fig burst_200-->81%<!--/fig-->.
- **Players who bet on recent cards** are wrongly flagged <!--fig memory_flagged-->4%<!--/fig--> of the time. They follow the count a little without knowing it.
- **Many alerts, if counters are rare.** With 1 counter in 200 players, about <!--fig wrong_200-->4 in 10<!--/fig--> alerts would be wrong. That is why a person reviews them.
- **Counters on camera, in films it hasn't been tuned on.** It missed all three. A camera that looks down steeply hides the chips, and without the bets nobody can be caught. With a very poor picture it can count a card twice.

[Full results and how they were measured](docs/RESULTS.md)

## How it works

Anyone's bets match the count now and then, by luck. The question is how much luck.

So the program deals shoes that never happened. For each player it makes 256 *phantom* counts, each what the count could have been after another shuffle, and asks which count the bets follow. Someone who ignores the count fits the real one no better than the phantoms. A counter fits the real one far better than nearly all of them. Wins, losses and streaks are taken out first, so doubling after a loss doesn't look like counting.

```mermaid
flowchart LR
  A[Simulator] --> E
  B[Typed by hand] --> E
  C[Camera, experimental] --> E
  E[Event feed: cards, bets, plays] --> T[Count and rounds]
  T --> P[256 phantom counts]
  P --> S[Score from nine numbers]
  S --> O[Operator screen: alert and reasons]
```

The score adds up the answers to nine questions, such as whether each bet follows the count, whether close plays do, and whether luck, habits or a hunch about recent cards explain the bets as well. The screen shows what each one contributed ([weights](docs/RESULTS.md#the-score)).

<details><summary>The nine questions</summary>

- Does each bet follow the count, given the bet before, also after allowing for someone who goes up after small cards and stays up?
- Is more money out when the count is good, also after allowing for the last few rounds?
- Does the player join and leave with the count?
- Do insurance and close plays, such as 16 against a 10, follow the count?
- How many playing mistakes? Counters make few, so these count against.
- Does one of 240 betting strategies that make money explain the bets better on this count than on phantom counts?
- Does it also explain them better than luck, the player's own habits, or a hunch about the last few rounds?
- Do the last few rounds explain the bets better than the whole shoe? That points to a hunch, so it counts against, unless some of the bets or plays follow the shoe in a way recent cards can't explain.
- Do the moments the player raises, sits down or leaves follow the count? This catches counters who bet big in short bursts, and those who raise a little on hunches but bet big only when the count agrees.

</details>

<details><summary>Reading the screen</summary>

Boxes on the film are the camera reader's own, and the number beside each is how sure it is. The film was read beforehand and the page plays that back, mistakes included. "Bets typed in" under a film means a person entered the bets. Scores run from 0 to 100: 50 means watch and 80 raises an alert. "Too early" means not enough evidence either way. An ordinary player can stay there all evening, as it takes a lot to rule counting out. And "can't judge" means the feed has faults, or most bets or the big ones could not be read, so a low score says nothing.

</details>

**Does the counting pay?** A casino only loses to counters who beat the house, so an alert gets one of three names. They are worked out again after every round:

| On the screen | Meaning |
|---|---|
| ALERT | Counting, and more likely than not to beat the house over a long run |
| watch | Counting, but too early to say if it beats the house |
| note | Counting but not beating the house. Said only after 10 rounds in a row at 95% certainty. The score and the alert stay on record |

This needs the [table's rules](docs/ASSUMPTIONS.md#about-the-long-run-edge), so give them with `--rules`. Without them an alert stays an alert, and says that the rules are missing.

**The game checks its own feed.** Six decks hold 24 aces, so a feed that reports 32 is wrong and the count is corrected. A dealer has no choices, so a dealer who seems to stop on 15 is a misread card. When every ten is read as a seven, <!--fig tens_caught-->89%<!--/fig--> of counters are still caught. Before these two checks it was 21%.

## Set up once for each table

The camera reader isn't meant to be pointed at a video of a table nobody has described. A casino knows its own tables: the chips and what they are worth, the deck, the layout and where the camera hangs. None of that changes from hand to hand, so it is given once and then used for every game at that table:

| Given once | How |
|---|---|
| Chips and their values | photos of each chip, on the [setup page](docs/PHOTO_SETUP.md) |
| Deck | a photo or a short film of 13 cards, to check that the reader knows them |
| Seats, betting places and where the camera looks from | found by `autosetup`, then [confirmed by a person](docs/LIVE_VIDEO.md) |
| Chip thickness, number of decks and house rules | typed in |

What was set up and learned in one game can be saved and [used for the next one](docs/LIVE_VIDEO.md#run-it), so the table is marked only once.

**Setup alone isn't enough yet.** With all of this given, and with tuning on the same two films, the camera alone [flagged the counter in both](#on-film), but could judge the other players in only one of them. At a third table, set up and saved in the same way but filmed from steeply above, it read the cards almost perfectly and most bets wrongly, and missed the counter twice. So the camera's place is part of the setup too.

## Could be improved by

Everything is read from one ordinary video, on purpose: no special chips, no extra hardware. That makes the bets the hard part, because a stack of chips seen from above hides most of itself. What would probably help most, first:

- **A second camera aimed at the bets**, low enough to see the edge of every chip. [DeepGamble](https://arxiv.org/abs/2012.08011) did this, with one camera above for the cards and others on the table for the bets. The program can already read a stack in a photo taken from there, but that isn't joined to the live run.
- **Chips that say what they are.** [MindPlay](https://www.technologyreview.com/2005/08/01/230554/the-digital-pit-boss/amp/) printed line patterns on the edges for its cameras to read, and some casino systems read a radio tag (RFID) inside each chip. The amount would then come from the chip and not from its colour.

Neither has been tried here.

## It was attacked on purpose

A second blackjack simulator, sharing no code with the first, was written only to beat the detector. The attack tried 260 disguises and kept the ones that still made money. Each round changed the design: [read the story](docs/RED_TEAM.md).

The disguise search itself isn't in this repository. This runs 31 fixed kinds of counter and 30 kinds of ordinary player from the second simulator against the detector, with 63 random disguises, in two to four minutes:

```
pip install -r redteam/requirements.txt
python redteam/attack.py
```

## Use it on a real game

[Open the recorder](https://zacbatistadecastro.github.io/countwatch/record.html) on a phone and tap in the bets and cards while a friend deals. It shows no count and no score, so whoever records can't give anything away. Save the file, then score it and add it to the "Real sessions" results:

```
python -m countwatch trial game-2027-01-10-2030-50rounds.jsonl
```

[Home testing](docs/HOME_TESTING.md) has a one-evening version and a fair blind test. To watch the scores move as you type instead, run `python -m countwatch live`.

<details><summary>All commands</summary>

| Command | What it does |
|---|---|
| `simulate out.jsonl --players counter_1_12,martingale,flat` | Simulate a table |
| `score out.jsonl` | Print each player's score and reasons |
| `replay out.jsonl` | Play a recording back on the operator screen |
| `manual` | Type a game in the terminal |
| `case people.json monday.jsonl friday.jsonl --who P1=anna` | Add up visits by the same person |
| `camera film.mp4` | Read a table video ([guide](docs/LIVE_VIDEO.md)) |
| `autosetup film.mp4` | Find the table, seats, betting circles and shoes in a film, for you to confirm ([guide](docs/LIVE_VIDEO.md)) |
| `footage film.mp4 --out page.html` | Make a page like the demo from your own film |
| `setup` | Teach the camera your own chips from photos ([guide](docs/PHOTO_SETUP.md)) |

Put `python -m countwatch` before each. The camera commands also need `requirements-camera.txt`.

</details>

## What it doesn't do

- **Prove anything.** Counting in your head is legal. An alert is a reason to look. "No sign" doesn't clear anyone.
- **Help a player.** There is no player-side display.
- **Identify people.** It never looks at faces. A recording holds whatever id you type for a player, so use P1, not a name.
- **Catch teams, shuffle trackers or hole carders.**

## Where things are

| Path | Contents |
|---|---|
| `countwatch/` | Count, tracker, phantom counts, score, simulator, operator screen |
| `countwatch/camera/` | Video to cards, bets and events (experimental) |
| `redteam/` | The second simulator and the attack |
| `scripts/` | Train, backtest, draw test videos, home test tools |
| `results/` | The last measurements, and [tables](results/tables.md) from the backtest |
| `docs/` | [Results](docs/RESULTS.md), [red team](docs/RED_TEAM.md), [assumptions](docs/ASSUMPTIONS.md), [checks of the simulator](docs/VERIFICATION.md), [next steps](docs/NEXT_STEPS.md) |

To repeat the work: `pip install -r requirements-dev.txt`, then `pytest`, about 10 minutes on four cores. `python scripts/figures.py` measures the main simulated figures again and writes them into these pages, which takes a few hours. Figures from older versions and from drawn video say so where they stand.

## Credits

Designed and directed by [Zac Batista de Castro](https://github.com/ZacBatistaDeCastro). The code, tests and documents, on both the building and the attacking side, were written with [Claude](https://claude.com/claude-code).

Earlier work: "Who's Counting?" (Zutis and Hoey, 2009) correlated bets with the running count on staged games. DeepGamble (arXiv 2012.08011) read cards and bets from video. CounterAttack (University of California, Irvine) did the same as a student project.

The cards in the drawn film are [Adrian Kennard's](https://www.me.uk/cards/) (CC0). The film of the real game is by [A1 Blackjack](https://www.youtube.com/watch?v=oKguZPl6oO0). It belongs to them, and the licence below doesn't cover it. The film of a hand of real cards is © 2024 Maksim Ivanovic, from [OpenCV-Blackjack-Counter](https://github.com/mivan50/OpenCV-Blackjack-Counter) (MIT licence). The camera models were trained partly on other people's pictures: [credits](docs/MODEL_CREDITS.md). This repository: [MIT licence](LICENSE).
