# Countwatch

**Software for the casino's side of the table. It follows the blackjack count, compares it with every player's bets, and tells surveillance who looks like a card counter, and why.** A person then decides.

Low cards leaving the deck help the player, and high cards leaving help the casino. A counter keeps a running tally of both, the *count*, and bets more when it is high. Nobody can see that tally. They can see the bets.

![A simulated game: cards are dealt, the count moves, and player P3 sets off an alert at round 37](docs/demo.gif)

P2 swings between 300 and 2,400 and scores 4 at that moment. P3 has never bet more than 300 and is flagged. Big swings aren't the sign of a counter. Swings that follow the count are.

[Try the demo in your browser](https://zacbatistadecastro.github.io/countwatch/), or run it (Python 3.10 or later):

```
pip install -r requirements.txt
python -m countwatch demo
```

## Results

| | Caught | Wrongly flagged |
|---|---|---|
| **Simulated** players, sessions of 60 to 400 rounds, average of six types of solo counter | 90% | 1.1% |
| The same, at the stricter "strong evidence" line | 80% | 0.09% |
| **Real sessions** with known answers | none yet | none yet |

A counter who openly bets up to 8 times their smallest bet is typically flagged after 37 hands. No real counter in a real casino has been tested, and real players will be harder.

**What it misses:**

- **Disguised counters on short visits.** The best disguises that still make money are caught 7% to 18% of the time in 100 rounds.
- **Players who bet on recent cards** are wrongly flagged 14% to 16% of the time. They follow the count a little without knowing it.
- **Most alerts, if counters are rare.** With 1 counter in 200 players, about 7 in 10 alerts would be wrong. That is why a person reviews them.
- **Stacked chips on camera.** On the one real table video tried, the camera kept the count to within 1 but couldn't read the stacked bets, so it missed the counter.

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
  P --> S[Score from five numbers]
  S --> O[Operator screen: alert and reasons]
```

The score adds up the answers to five questions, and the screen shows what each one contributed ([weights](docs/RESULTS.md#the-score)):

- Does each bet follow the count, given the bet before?
- Is more money out when the count is good?
- Does the player join and leave with the count?
- Do insurance and close plays, such as 16 against a 10, follow the count?
- How many playing mistakes? Counters make few, so these count against.

**The game checks its own feed.** Six decks hold 24 aces, so a feed that reports 32 is wrong and the count is corrected. A dealer has no choices, so a dealer who seems to stop on 15 is a misread card. When every ten is read as a seven, these two checks lift the catch rate from 21% to 85%.

## It was attacked on purpose

A second blackjack simulator, sharing no code with the first, was written only to beat the detector. The attack tried 260 disguises and kept the ones that still made money. Each round changed the design: [read the story](docs/RED_TEAM.md).

The disguise search itself isn't in this repository. This runs 31 fixed kinds of counter and 30 kinds of ordinary player from the second simulator against the detector, in about a minute:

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
| `setup` | Teach the camera your own chips from photos ([guide](docs/PHOTO_SETUP.md)) |

Put `python -m countwatch` before each. The camera commands also need `requirements-camera.txt` and [model files](docs/LIVE_VIDEO.md#model-files), which are not in this repository.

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
| `results/` | [Tables](results/tables.md) from the last backtest |
| `docs/` | [Results](docs/RESULTS.md), [red team](docs/RED_TEAM.md), [assumptions](docs/ASSUMPTIONS.md), [checks of the simulator](docs/VERIFICATION.md), [next steps](docs/NEXT_STEPS.md) |

To repeat the work: `pip install -r requirements-dev.txt`, then `pytest`. `scripts/train.py` takes about 10 minutes and `scripts/evaluate.py` about an hour on four cores.

## Credits

Designed and directed by [Zac Batista de Castro](https://github.com/ZacBatistaDeCastro). The code, tests and documents, on both the building and the attacking side, were written with [Claude](https://claude.com/claude-code).

Earlier work: "Who's Counting?" (Zutis and Hoey, 2009) correlated bets with the running count on staged games. DeepGamble (arXiv 2012.08011) read cards and bets from video. CounterAttack (University of California, Irvine) did the same as a student project. [MIT licence](LICENSE).
