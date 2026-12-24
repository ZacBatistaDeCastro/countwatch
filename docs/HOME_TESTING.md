# Testing at home

## The quick version: one evening

Fun, and a first real line in the results. It proves little on its own.

You need two friends, 2 decks and chips. One friend counts, the other bets as they like, and you deal and record.

1. Print the counter card and give it to the friend who counts: `python scripts/bet_card.py --decks 2 --spread 8 --unit 5 --chips white=1,red=5,green=25,black=100`, then open `docs/bet_card.html`. The table on it does the arithmetic, but the friend needs some practice at keeping the tally first.
2. Open the recorder on a phone: `https://zacbatistadecastro.github.io/countwatch/record.html`, or `docs/record.html` on a laptop. Choose 2 players and 2 decks.
3. Deal 5 shuffles, about 50 rounds. Before each deal tap every bet, then tap each card as it lands. A round of two players takes 10 to 15 taps. **The bets matter most**, so check them before you tap "Bets are right".
4. Tap Finish, say who was counting, save the file and move it to the project folder. Then:

   ```
   python -m countwatch trial game-2027-01-10-2030-50rounds.jsonl
   python -m countwatch replay game-2027-01-10-2030-50rounds.jsonl     # watch it on the operator screen
   ```

The recorder shows no count and no score. It works out whose turn it is, fills in every hit, and Undo goes back as far as you like. The game stays on the phone if the page closes, but save the file the same evening: some phone browsers clear pages that have not been opened for a week. Tap "Not seen" for a card you missed. After a shuffle, always tap Shuffled: without it the count is wrong for the rest of the game. If you forgot, or tapped a wrong card or bet some rounds ago, "Fix an earlier round" puts it right. A misdealt round can be voided under Finish.

## The full version

This is a test in three stages. Each stage checks one part, so that when something fails you know which part it was.

| Stage | What it tests | Works today |
|---|---|---|
| 1. Software only | Your typing, the count and the scores | Yes |
| 2. Cards on camera | How well a camera reads cards and chips | Yes on drawn video. On one small, blurry video of a real table it was not good enough yet. |
| 3. Blind test | Whether the scores pick out the friend who counts | Yes, typed. With the camera too, once stage 2 passes |

You need 2 decks, chips in four colours, and two friends. Stage 2 also needs a phone fixed above the table.

**Before you film or record anyone:** ask each friend for their consent. Tell them what is recorded, that software will score how they bet, and when you will delete it. Do not commit footage of friends. Video files and the `footage/` folder are in `.gitignore`, so keep everything there. Frame the shot on the cards and chips, not faces.

Run every command from the project folder.

## Stage 1: software only

Deal a few rounds to yourself and type what you see.

```
python -m countwatch manual --decks 2 --players 2      # type in the terminal
python -m countwatch live                              # or type in a browser at http://127.0.0.1:8765
```

Type `help` for the short commands. The session is saved to `session.jsonl` after every round. Use `--save other.jsonl` for a new one. If the file already exists, the session continues where it stopped.

1. Deal 1 full shuffle, about 10 rounds. Keep your own Hi-Lo running count on paper. It must match the program after every round.
2. Deal both decks right to the end. The running count must finish at exactly 0.
3. Make a typing mistake on purpose, then correct it with `undo`.
4. Score the saved session, and make a page to look through it:

```
python -m countwatch score session.jsonl
python -m countwatch replay session.jsonl --out page.html
```

Go on when two full decks in a row finish at 0 with no unexplained difference.

## Stage 2: cards on camera

The camera reader has been tested mostly on drawn video, so this stage is its first proper test on a table set up for it. Follow [LIVE_VIDEO.md](LIVE_VIDEO.md) to print the markers, set up the phone and run it. Everything stays on your own computer.

First run the deck test described there. It takes a minute and tells you which ranks your deck and light get wrong. Then start with 2 minutes of film, not a whole evening. Check that it reads those cards before you play on.

### The true log

Write one line per card, in the order the cards are turned face up. The columns are `shoe,order,rank`. Start a new shoe number after each shuffle. Write a ten as `10` or `T`. A suit column is ignored.

To compare a filmed session, give the event file as the second file:

```
python scripts/evaluate_cards.py true_cards.csv camera.jsonl --decks 2
```

Do not make this log from the program's own output. Then you would be comparing the program with itself.

**How many cards:** deal both decks to the end 3 times. That is 312 cards, 24 of each rank.

```
python scripts/evaluate_cards.py true_cards.csv detected_cards.csv --decks 2
```

To see what the report looks like, use the sample files. They are synthetic: a random generator made the cards and the errors. They say nothing about a real camera.

```
python scripts/evaluate_cards.py data/samples/true_cards.csv data/samples/detected_cards.csv --decks 2
```

Add `--json` for machine-readable output. The second file can also be a `.jsonl` event file.

### Reading the report

- **Missed**: a card was dealt and never reported. The report lines the two lists up first, so one missed card counts as one miss.
- **Seen but not read**: a card was noticed but its rank was not. This does less harm, because the program knows it does not know.
- **Misread**: reported as another rank. A king read as a queen does not move the count. A 5 read as a 9 does. The report shows both numbers.
- **Extra**: a card was reported that was never dealt, often the same card counted twice.
- **Running count error**: the worst and final error in each shoe, and for how many cards the count was wrong. One early miss can leave the count wrong until the next shuffle. A final error of 0 can hide two errors that cancel.
- **Could be up to**: the highest error rate that still fits your result. It is a one-sided 95% exact binomial (Clopper-Pearson) limit. With 0 errors in 300 cards the true rate could still be 1.0%. To show less than 0.1% with no errors, you would need about 3,000 cards.

Cards logged in swapped order show up as one miss and one extra. Check the film before you blame the reader.

Three sessions in the same light with the same decks are not three independent tests. Repeat with other light, another deck and faster dealing.

As a first target, aim for under 1% missed cards and under 1% misreads that change the count. That is a working target, not a proven limit.

## Stage 3: blind test with two friends

One friend secretly follows a card that says how to bet with the count. The other secretly follows an ordinary style: the same bet, whim, raising after losses, or raising after wins. You deal and record. You do not know who is who. The whole test is 25 shuffles, about 250 rounds, so spread it over several evenings.

### Prepare

1. Print the cards, 2 copies of both pages. Change the options to fit your chips.

   ```
   python scripts/bet_card.py --decks 2 --spread 8 --unit 5 --chips white=1,red=5,green=25,black=100
   ```

   This writes `docs/bet_card.html`. Open it in a browser and print it. Each page fits on one sheet of A4 or US Letter.
2. Let both friends practise the counter card, not just one. Someone new to counting needs a few hours. Start by counting down one deck, which must end at 0.
3. While you are out of the room, a friend draws the roles:

   ```
   python scripts/bet_card.py --draw 25 --block 5 --players Ann,Ben
   ```

   This makes 5 recordings of 5 shuffles. Each friend opens only their own slip in `footage/sealed/`. Nobody opens `SEALED_do_not_open.csv` until the end. Leave out `--seed`, because anyone who knows the seed can repeat the draw.

A role stays the same for a whole recording. The program builds up evidence about a person over many hands, so do not swap roles in the middle of a file. Start a new recording each time.

### Play

- Shuffle after about three quarters of the cards. With two players this gives about 10 rounds per shuffle.
- Both friends play every round, one spot each, without surrender. The card has the same playing rules for both.
- Record on the [recorder page](record.html): every bet before the deal, and every card and decision. It shows no scores, so you stay blind too. Start a new recording for each block of 5 shuffles.
- Leave "Who was counting?" empty until the sealed file is open.
- Before you open the sealed file, save each recording without the answers and run `python -m countwatch score game-....jsonl`. Write down who you think counted, **from the final scores only**, and whether each player was flagged. A flag is an alert at any point: a score of 80 or more. "Review first" is not a flag.

### How many shuffles

These numbers are **simulated and preliminary**. They come from 200 simulated tables per line, two players, the `home_2d` rules, and detector version 0.6. The counter spreads 1 to 8. The other player follows one of the four ordinary styles on the card.

| Counter flagged after | 5 shuffles (about 50 rounds) | 10 shuffles (about 100) | 20 shuffles (about 200) |
|---|---|---|---|
| Card followed exactly | 100% | 100% | 100% |
| With human slips | 82% | 98% | 100% |
| Slips, plus 3% of cards missed, 3% misread, 5% of bets wrong | 40% | 80% | 98% |

The ordinary friend was not flagged in any of these 600 tables. The counter had the higher score in nearly all of them. With 200 tables per line, each figure can be off by a few points.

So 5 shuffles per recording should be enough if the friend follows the card and you type carefully. If the friend is still learning, or a camera reads the cards, use `--block 10`.

At home, expect worse. Real friends make mistakes that the simulator does not have. If your result is much worse than the table, first check the typed cards, then whether the friend really followed the card.

The model may be retrained. The code at the end of this page repeats the numbers with the current model.

### Reading the result

Guessing alone gets one recording right half the time. Repeat it:

| Recordings, all correct | Chance of doing that by guessing |
|---|---|
| 1 | 50% |
| 3 | 12.5% |
| 5 | 3.1% |
| 7 | 0.8% |

Report these three things separately:

1. In how many recordings the counter had the higher score.
2. In how many recordings the counter was flagged.
3. In how many recordings the ordinary friend was flagged. This is a false alarm.

Then open the sealed file and compare. Count every recording, including the ones that went badly. If you stop early or drop some, the table above no longer applies.

### Add it to the results view

After the sealed file is open, open each recording on the recorder page, fill in who was counting and save it. Then add **every** recording, good or bad:

```
python -m countwatch trial game-2027-01-10-2030-50rounds.jsonl game-2027-01-12-1900-48rounds.jsonl
python -m countwatch trial session.jsonl --truth P1=counter,P2=ordinary --date 2027-01-15    # typed with `live`
python -m countwatch trial                    # print the totals
```

This writes `results/real_sessions.json`, which the results view of the operator screen reads. It holds player numbers, scores and the known answers, with no names, cards or bets. The recordings themselves are not committed: they hold whatever you typed as a player's id. Real and simulated figures are never mixed. The same recording added twice counts once, and `--remove SESSION` takes one out. If the bets came from the camera, add `--entry camera`.

To update the demo page as well, run `python -m countwatch demo --out docs/index.html` and commit both files.

Totals are shown as "3 of 4", with the range that so few sessions still allow. Don't change the detector in response to these sessions and then count them again: they would no longer be a test.

## What this cannot prove

- **It does not measure false alarms in a casino.** Five recordings with no false alarm still fit a true rate of 45% (the same one-sided 95% limit). A real estimate needs many hundreds of ordinary players.
- **It does not cover all ordinary players.** Your friend plays one of four simple styles. In simulation, players whose bets follow a memory of recent cards were flagged about 15% of the time. They follow a rough count without knowing it.
- **It does not test a counter who hides.** The card tells your friend to follow the count openly. Skilled counters use smaller jumps, cover bets and breaks.
- **It is not a test of 6 or 8 deck games.** With 2 decks the count moves faster, so counting shows sooner.
- **It says nothing about cameras** if you type the cards and bets.
- **A flag is not proof about a person.** It is a reason for someone to look more closely.

## Repeat the simulation

Save this as `footage/home_sim.py` and run `python footage/home_sim.py` from the project folder. It uses two processes and takes one to two minutes.

```python
import random
import sys
from multiprocessing import Pool

import numpy as np

sys.path[:0] = [".", "scripts"]
from bet_card import STYLES
from countwatch.detector import ALERT_LINE, Detector
from countwatch.errors import ErrorModel, inject
from countwatch.features import features
from countwatch.players import Counter, Player
from countwatch.rules import PRESETS
from countwatch.sim import Seat, Table
from countwatch.tracker import SHOE, run

RULES, DET = PRESETS["home_2d"], Detector.load()
SHUFFLES, RUNS = (5, 10, 20), 200
CASES = {"card followed exactly": (False, ErrorModel()),
         "with human slips": (True, ErrorModel()),
         "slips, 3% cards missed, 3% misread, 5% bets wrong": (True, ErrorModel(0.03, 0.03, 0.05))}


class CardStyle(Player):
    """An ordinary friend following one style from the bet card."""
    units = 0

    def raw_bet(self, view):
        self.units = STYLES[self.style][2](self.last, self.units, self.rng)
        return self.units


def job(args):
    seed, (human, errors) = args
    rng = random.Random(seed)
    friend = CardStyle(rng, RULES, base=1)
    friend.style, friend.cap, friend.p_insure = rng.choice(list(STYLES)), 8, 0
    counter = Counter(rng, RULES, spread=8, base=1, human=human)
    events = Table(RULES, [Seat("A", counter), Seat("B", friend)], rng).run(240)
    logs = run(inject(events, errors, rng)).logs
    out = []
    for n in SHUFFLES:
        scores, flagged = [], []
        for p in "AB":
            X, rows = features(logs[p], RULES.decks)
            early = np.array([logs[p].rows[i][SHOE] <= n for i in rows])
            s = DET.score(X)
            scores.append(s[early][-1])
            flagged.append(bool(s[early].max() >= ALERT_LINE))
        out.append((*flagged, scores[0] > scores[1]))
    return friend.style, out


if __name__ == "__main__":
    wrong = {s: [] for s in STYLES}
    with Pool(2) as pool:
        for name, case in CASES.items():
            res = pool.map(job, [(s, case) for s in range(RUNS)])
            print(name)
            for i, n in enumerate(SHUFFLES):
                hit, false, top = (sum(r[i][j] for _, r in res) / RUNS for j in range(3))
                print(f"  {n:2} shuffles: counter flagged {hit:.0%}, ordinary friend flagged {false:.0%}, "
                      f"counter had the higher score {top:.0%}")
            for style, r in res:
                wrong[style].append(r[-1][1])
    print("ordinary friend flagged within 20 shuffles, by style: "
          + ", ".join(f"{s} {sum(w)}/{len(w)}" for s, w in wrong.items()))
```
