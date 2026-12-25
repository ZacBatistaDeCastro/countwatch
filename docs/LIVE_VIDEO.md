# Camera reader

Reads a table video, or a live camera, and scores the players as it plays. The home setup is one phone above the table, two decks and up to three players. Films of tables with up to five seats can be read too.

**Trust it on your own table only after the two-minute check below.** Most of the testing was on drawn video, which is easier than a real table: the light is simpler, the cards are flat and clean, and hands move in set ways. It has read four films of real tables for the first time, start to finish. **It missed the counter in all three that had one, and in the fourth it couldn't judge anyone** ([results](../README.md#on-film)). It has never seen casino footage.

## Set up

1. `pip install -r requirements-camera.txt`
2. Open [camera_mat.html](camera_mat.html) and print it at 100% scale. Check the 100 mm line with a ruler. Page 3 shows where everything goes.
3. Tape the four corner markers flat, 830 mm apart across and 610 mm apart down, measured between their centres.
4. Fix the phone above the table, in landscape, with all four markers in view. Lock focus and exposure. Film in 4K if you can, otherwise 1080p.
5. Film 10 seconds of the empty table and check the view:

```
python -m countwatch camera test.mp4 --check view.jpg
```

It tells you how many markers it sees and how wide a card is. **Aim for 80 pixels or more.** The white boxes in `view.jpg` must sit where the cards and chips will lie.

6. **Test the deck.** Lay A 2 3 4 5 6 7 in one row and 8 9 10 J Q K in a row below it, a finger apart, left to right as the camera sees them. Take a photo or film 5 seconds, then:

```
python -m countwatch camera deck.mp4 --deck-test
```

It names any rank it misreads and says whether that would move the count. Do it once with a red suit and once with a black one. A blurry picture fails here too, before it costs you an evening.

## Rules while filming

- **Chips flat and side by side, not stacked.** From straight above, a stack looks like one chip. White is 1, red 5, green 25, black 100, unless you [set up your own chips from photos](PHOTO_SETUP.md) and add `--table table.json`.
- Bets go down before the first card. Keep chips inside their box. For a double or split, add the chips beside the first ones.
- Fan the cards so that every corner number shows. Lay split hands apart.
- After each round, clear all cards and leave the table empty for a second.
- To shuffle, clear the table and lay the SHUFFLE marker in the middle for at least 3 seconds. Without it, the old count carries on.
- **Insurance: lay the extra chips beside the bet** once the dealer shows the ace, up to half the bet (one chip if the bet is one chip). Leave them for two seconds, and take them back before play goes on.
- **No surrender.** The camera does not see it.
- Start filming with an empty table and a fresh shuffle. Otherwise add `--mid-shoe`.
- Keep faces out of the shot, and ask everyone first. See [HOME_TESTING.md](HOME_TESTING.md).

## Run it

```
python -m countwatch camera game.mp4 --save camera.jsonl
python -m countwatch camera game.mp4 --show 8766          # also a live page: picture, count and scores
python -m countwatch camera 0 --show 8766                 # a camera plugged into the computer
```

After each round it prints the count, each bet and each score. At 80 it prints ALERT with the reasons, for a person to review. The saved file opens with `python -m countwatch replay camera.jsonl`. In the live page you can type corrections.

**A camera that never moves can do without markers:** give the table's four corners in the picture with `--corners "x,y x,y x,y x,y"`, in the order top left, top right, bottom right, bottom left. It then cannot see a shuffle.

**Or let it work the table out by itself:**

```
python -m countwatch autosetup game.mp4                     # writes game.setup.json and opens a page to check it
python -m countwatch camera game.mp4 --setup game.setup.json
python -m countwatch footage game.mp4 --setup game.setup.json --out game.html
```

It looks through the film once and finds the camera's angle, the dealer, the seats, the betting circles, when the camera moved, and where each shoe starts and ends. What it isn't sure of becomes a question on the page. **Nothing is read until you have confirmed the setup**, and changing it means confirming again. `--setup` replaces `--layout`, `--corners` and `--play`.

What it needs:

- One film of the whole table, at least a few rounds, with the dealer's cards in view. The camera may be bumped but not carried, zoomed or cut between angles.
- Standard cards, 63 by 88 mm. They are its ruler.
- Felt that is darker than the cards.

What to look at on the page:

- **Betting places.** Printed circles and boxes are found on the felt. In a box, bets are expected in its middle. Without either the place is guessed from where the cards lie, and can be off by half a circle. Drag it right. Where a seat also has circles for side bets, check that the yellow one is on the main bet.
- **Shuffles.** They are told by cards spread out on the felt, a long pause, or the pile of played cards that is suddenly gone. The last one also finds a shuffle that was cut out of the film, if the pile is in the picture and the film starts with a fresh shoe. A shuffle that only the pile gives away is put to you as a question. A shorter pause becomes a question, and so does a shuffle between two shoes that would fit in one. Give the right `--decks`. Without a pile to go by, a shuffle that was cut out goes unnoticed, so the page always asks whether every shuffle is marked. If one isn't, go to that moment and press Split at the picture.
- **One or two rounds with a long pause beside them.** They become a stretch of their own, and the page asks whether they were play and whether the cards were shuffled beside them. Your answers join them to the right shoe. A setup that contradicts your answers can't be confirmed.
- **Seats** that seldom had cards. A seat that never played is not found.

**Stacked bets** can be read when that fixed camera looks at the table at a slant, so that it sees both the top and the near side of a pile:

```
python -m countwatch camera game.mp4 --layout table.layout.json --corners "x,y x,y x,y x,y" --table table.json --stacked 3.45
```

- `--table` holds photos of your chips from above, made with [`setup`](PHOTO_SETUP.md).
- If your rules differ from the preset, say so: `--decks`, `--dealt 0.84` for how deep the shoe is dealt, `--burn` for cards put aside. A wrong `--dealt` makes the last rounds of each shoe look like a missed shuffle. They are then left out, and at the end the program says how many and which value fits. With `--setup` or `--play` the shuffles are known, so those rounds are scored whatever `--dealt` says.
- 3.45 is how many mm one chip adds to a pile. Measure ten chips and divide.
- The layout's betting places must fit the printed circles. Bets are read 2.2 seconds after the first card, as some go down late.
- Insurance is read from chips on the line in front of the cards, while the dealer shows an ace.
- Expect to tell a raised bet from a small one, not every exact amount. When it saw the chips but isn't sure what they come to, it passes on the likeliest amount, marked as unsure (`$25?` on screen). The score uses it. Whether someone beats the house is worked out without it, and nobody is cleared on such bets. A pile that isn't found, or not looked at in time, is reported as unread.
- The first picture after starting the program can take 12 seconds. Start it before the first hand, or that round is lost.
- Piles are slow to read. A film just takes longer. On a live camera they are read on the side, and a bet that comes too late is left unread.

**A table you play at again** only needs setting up once. Add `--learn` to one game, and start the next one with what was written down:

```bash
python -m countwatch camera game1.mp4 --layout table.layout.json --corners "x,y x,y x,y x,y" --table table.json --stacked 3.45 --learn table7.profile.json
python -m countwatch camera game2.mp4 --profile table7.profile.json
```

Use a table map with **every** betting place on it, also those that stay empty in the first game: only those places are read later. The profile holds that map, your chips, how wide they are on that map, and what the empty betting places look like. The table is found by the print on its cloth, so the camera may stand elsewhere, and there are no corners to mark. Another table is refused. The profile holds pictures of the table, so keep it as private as the film. It needs a fixed camera and a cloth with print on it.

`--layout home_3p` takes three players. A layout can also be a `.json` file for another table.

## Make a page like the demo

```
python -m countwatch footage game.mp4 --out game.html
```

It reads the film once and writes `game.html`, with `game.mp4` and `game.reading.json` beside it. The page plays the film with a box round every card and chip, beside the count, the bets, the scores and any alert. Every box, name and confidence is what the reader gave for that moment, mistakes included. Sound is left out.

- `--embed` puts the film inside the page, as one file to send to someone.
- `--play 112-898 1062-2003` keeps only those stretches, in seconds, each as a new shoe. Use it for a film without markers, where a shuffle can't be seen. `--setup` does it for you.
- `--corners` may be given once for each stretch, if the camera moved in between.
- `--typed-bets bets.jsonl` takes bets and insurance from an event file, for a table whose chips are stacked. The page then says that they were typed in.
- Run it again without a film to rewrite the page from its last reading.

**Only publish a film that is yours or that you have permission for,** and ask everyone in it.

## First test on a real table

Film 2 minutes, then compare what it read with what you dealt. If cards are misread, the deck's print is the likely reason. If cards are missed, look at glare, focus and card width first. Go on to the long sessions in [HOME_TESTING.md](HOME_TESTING.md) only when those 2 minutes are right.

## Results

**On new tables it isn't good enough yet.** Of three films of new tables, two had a counter and both were missed, because of lost cards, misread plays and bets that couldn't be read. In the third it couldn't judge anyone, because most bets were misread. A fourth film, of a table it already knew, went no better: 1 card wrong of 289, but only 9 of the counter's 44 bets read for sure, and the counter was missed ([README](../README.md#on-film)). What follows is how well it reads, mostly on films and drawings that were used to improve it.

Card mistakes are cards missed, misread or counted twice, compared with what was dealt. A score of 80 raises an alert.

**A sharp film of a real table: 99% of the cards.** 1080p, a fixed camera without markers, three seats and three shoes of six decks. The table's corners and the stretches of play were given by hand. A card is about 100 pixels wide. The key was made from the pictures by two separate readings, which agreed on every card, and each shoe's dealt and leftover cards add up to exactly 24 of every rank.

| Shoe | Hands found | Cards right | Missed | Misread | Extra | Count at the end, off by |
|---|---|---|---|---|---|---|
| 1, used while fixing | 23 of 23 | 261 of 262 | 1 | 0 | 1 | 1 |
| 2, kept aside | 22 of 22 | 257 of 261 | 3 | 1 | 8 | 4 (6 at worst) |
| 3, kept aside | 25 of 25 | 265 of 269 | 4 | 0 | 3 | 2 |

These cards were read by an older version, which couldn't read stacked bets. The current one reads them too, and flags the counter at hand 20. With the bets and insurance typed in, the seat that counts was flagged at round 20 and ended on 93. The other two stayed at 3 or below. With everything typed in, that seat is flagged at round 20 and ends on 100.

**An older, small film of a real table: the count is right, the bets are not.** A 17-minute video of 40 hands, only 640 by 360 pixels, so a card is about 40 pixels wide and not the 80 you should aim for. The chips were stacked.

| | Before | Now |
|---|---|---|
| Cards right | 242 of 256 | 247 of 256 |
| False cards | 13 | 2 |
| Hands with every card right | 25 of 40 | 36 of 40 |
| Running count at the end (should be -5) | -17 | -6 |
| Hands with the right bet amounts | 17 of 40 | 17 of 40 |

The player in it is a known counter. The camera alone scores them 0 to 5, which is a miss. With its own cards and the bets and insurance typed in by hand, it gave 72 and "review first" on the score of version 1.1. With everything typed in, the current score gives 100. So stacked chips are what is left to solve there.

The changes were made on drawn video, not tuned to this one. But earlier faults were found on it, so it is not an independent test.

**Small and blurry picture, or rough handling.** Eight drawn sessions. Cards were 40 pixels wide in the first two rows. The dealer lifted a card to turn the hole card, pushed cards about and raked them in.

| Sessions | Cards | Mistakes | Worst count error |
|---|---|---|---|
| Small and blurry, used while fixing (2) | 463 | 1 (79 at first) | 1 |
| Small and blurry, kept aside (2) | 993 | 8 (24 at first sight) | 1 |
| Sharp, used while fixing (2) | 395 | 0 | 0 |
| Sharp, kept aside (2) | 892 | 0 | 0 |

At first sight, one fault caused most of the 24: the bare table was never learned from a shaking picture. The 8 come after that fix, so they are no longer a first look. A small, blurry picture is what makes the count drift. In a sharp one, rough handling cost nothing.

**Drawn two-deck table, four full sessions of 60 rounds.** Eight players, three of them counting.

| Session | Cards | Mistakes | Worst count error | Counter's score, true cards → camera |
|---|---|---|---|---|
| Common deck 1 | 487 | 0 | 0 | 88 → 88, alert |
| Common deck 2 | 496 | 0 | 0 | 99.5 → 98, alert |
| Deck with very low corner numbers | 494 | 3 (26 before) | 1 | 92 → 92, alert |
| Common deck 2, nobody counting | 480 | 0 | 0 | no counter |

None of the five ordinary players was flagged, but one scored 64 with the camera against 3 with everything known. Their badly timed insurance bets are what clears them, and this video was drawn without the chips for them.

**Insurance.** Four more sessions of 20 rounds were drawn with insurance chips. All nine insurance bets were seen and none was invented, in 651 cards with 1 mistake.

**Harder conditions, 24 rounds each.**

| Condition | Cards | Mistakes | Worst count error |
|---|---|---|---|
| 720p | 202 | 0 | 0 |
| Glare | 191 | 0 | 0 |
| Hands often in the way | 196 | 0 | 0 |
| Shaking phone | 196 | 0 | 0 |
| Fast dealing | 199 | 0 | 0 |
| Untidy cards | 193 | 0 | 0 |
| Dim light | 186 | 2 | 1 |
| Out of focus | 199 | 2 | 1.4 |

One bet was misread in dim light.

**A few card mistakes can hide a counter.** On the deck with low corner numbers, 26 mistakes in 494 cards once took a clear counter from 92 to 59. False cards that lean one way are the worst kind, because the count drifts and never comes back. The deck check and dealer check described in [RESULTS.md](RESULTS.md) win part of that back. Test your deck first.

**Six new card designs, measured with the previous card model.** 6 to 12 rounds each, 413 cards, 7 mistakes. One card was counted twice, which version 0.7.1 fixes. The other six were all in one design, where **every ten was read as a seven**. That design prints a "T" on its tens. Nearly all real decks print "10", so expect this to be rare. It is still a fair example of a deck that leans one way. That moved the count by 6 in 78 cards. The other five designs had no misreads.

Version 0.9 read four of the six again, including both with mistakes: 312 cards, no mistakes. In one of them two player decisions were read wrongly, so check plays as well as cards.

Three more 60-round videos of that one design were then drawn, each with a counter (1-8 spread) and an ordinary player. The reader itself was not changed.

| Video | Cards | Tens read as sevens, nearly all the mistakes | Score with perfect reading | Score, version 0.7.1 | Score, version 0.8 |
|---|---|---|---|---|---|
| 1 | 431 | 37 | 97 | 13 | 90, alert |
| 2 | 498 | 37 | 99.7 | 2 | 85, alert |
| 3 | 421 | 29 | alert, then 52 | 2 | 32, missed |

In all three, version 0.8 warned that there were too many sevens and too few tens. No ordinary player scored above 4. It is a repair, not a cure. Run the deck test before you trust a deck.

**Speed:** 13 to 19 pictures a second at 1080p on a drawn table for two, on four cores of a 2.1 GHz server processor with no graphics card. The reader takes 12 at most, so it keeps up there. It reads again only what changed, so a dark, noisy or small and blurry picture, more seats, or a crowd of moving hands makes it slower: 6 to 12 a second. No laptop has been tried. On a live camera, a slower computer skips pictures. A recorded file is never dropped behind, it only takes longer. Piles of chips are read beside the live pictures, so it doesn't stand still for them. On two cores that gave 7 pictures a second on two real films, with a score on the page at most 8.4 seconds after the cards were cleared. A pile read too late counts as unread.

The numbers for drawn video, and for the small film on an older version: `results/live_video.json`. Repeat them with `scripts/camera/render_table.py` and `scripts/camera/evaluate_video.py`.

## Model files

The six camera models are in `countwatch/camera/`, 37 MB together. What they were trained on, whose work that was and how well they read: [MODEL_CREDITS.md](MODEL_CREDITS.md). `cards.onnx`, `stacks.onnx` and `ladder.onnx` can't be rebuilt from this repository. `scripts/camera/train_reader.py` trains a smaller version of `reader.onnx`, and `scripts/camera/count_chips/` trains `bets.onnx` and `piles.onnx`.

## How it works

1. The markers give the exact position of the table in every frame, so a bumped phone corrects itself.
2. Each zone is flattened to a top-down picture. One small network finds the corner numbers of cards, another the chips. The spots on the card are then compared with the pattern each rank should have, as a second look.
3. Corners are joined into cards and followed over time. A card counts once, after it has lain there for 0.8 seconds, and is remembered while a hand covers it.
4. Round logic turns cards and chips into bets, hits, doubles, splits and stands.
5. Those events go to the same tracker and detector as typed play.

## Known limits

- `autosetup` was tried on four films of home tables and on drawn tables, never on a casino's film. Betting boxes and shuffles that only the pile of played cards gives away were seen on one of them.
- Stacked chips can't be read from straight above, and from a slant the amount is often one chip off. A second, low camera would read them better.
- At most two hands per spot. A seat is treated as one person.
- A card never seen face up is not counted.
- The colour of the light is measured on the cards and on the markers, and taken out before chips are read. It needs a few white cards in view first, and in deep yellow light it has only been tried on computed light.
- Suits are not read. They do not matter for the count.
- The card model was trained on generated tables made from openly licensed card art. The chip model was trained on drawn chips only. An unusual deck, or chips with busy patterns, may need more training: `scripts/camera/train_reader.py`.
