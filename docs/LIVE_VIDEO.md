# Camera reader

Reads a table video, or a live camera, and scores the players as it plays. One phone above the table, two decks, up to three players.

**Trust it on your own table only after the two-minute check below.** Most of the testing was on drawn video, which is easier than a real table: the light is simpler, the cards are flat and clean, and hands move in set ways. It has seen one real table, in a small and blurry video, where it now keeps the count but can't read the stacked bets. It has never seen casino footage.

## Set up

1. `pip install -r requirements-camera.txt`
2. Copy `cards.onnx` and `reader.onnx` into `countwatch/camera/`. See [Model files](#model-files).
3. Open [camera_mat.html](camera_mat.html) and print it at 100% scale. Check the 100 mm line with a ruler. Page 3 shows where everything goes.
4. Tape the four corner markers flat, 830 mm apart across and 610 mm apart down, measured between their centres.
5. Fix the phone above the table, in landscape, with all four markers in view. Lock focus and exposure. Film in 4K if you can, otherwise 1080p.
6. Film 10 seconds of the empty table and check the view:

```
python -m countwatch camera test.mp4 --check view.jpg
```

It tells you how many markers it sees and how wide a card is. **Aim for 80 pixels or more.** The white boxes in `view.jpg` must sit where the cards and chips will lie.

7. **Test the deck.** Lay A 2 3 4 5 6 7 in one row and 8 9 10 J Q K in a row below it, a finger apart, left to right as the camera sees them. Take a photo or film 5 seconds, then:

```
python -m countwatch camera deck.mp4 --deck-test
```

It names any rank it misreads and says whether that would move the count. Do it once with a red suit and once with a black one. A blurry picture fails here too, before it costs you an evening.

## Rules while filming

- **Chips flat and side by side, never stacked.** From above, a stack looks like one chip. White is 1, red 5, green 25, black 100, unless you [set up your own chips from photos](PHOTO_SETUP.md) and add `--table table.json`.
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

`--layout home_3p` takes three players. A layout can also be a `.json` file for another table.

## First test on a real table

Film 2 minutes, then compare what it read with what you dealt. If cards are misread, the deck's print is the likely reason. If cards are missed, look at glare, focus and card width first. Go on to the long sessions in [HOME_TESTING.md](HOME_TESTING.md) only when those 2 minutes are right.

## Results

Card mistakes are cards missed, misread or counted twice, compared with what was dealt. A score of 80 raises an alert.

**One real table: the count is right, the bets are not.** A 17-minute video of 40 hands, only 640 by 360 pixels, so a card is about 40 pixels wide and not the 80 you should aim for. The chips were stacked.

| | Before | Now |
|---|---|---|
| Cards right | 242 of 256 | 247 of 256 |
| False cards | 13 | 2 |
| Hands with every card right | 25 of 40 | 36 of 40 |
| Running count at the end (should be -5) | -17 | -6 |
| Hands with the right bet amounts | 17 of 40 | 17 of 40 |

The player in it is a known counter. The camera alone scores them 0 to 5, which is a miss. With its own cards and the bets and insurance typed in by hand, it gives 72 and "review first". With everything typed in, 99. So stacked chips are what is left to solve there.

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

**Speed:** 9 to 11 pictures a second on three cores of a 2.1 GHz server processor, with no graphics card. The reader takes 12 at most, so it nearly keeps up live. A recent laptop should do the same, but that has not been tried. On a live camera, a slower computer skips pictures. A recorded file is never dropped behind, it only takes longer.

All numbers: `results/live_video.json`. Repeat them with `scripts/camera/render_table.py` and `scripts/camera/evaluate_video.py`.

## Model files

`cards.onnx`, `reader.onnx` and `stacks.onnx` (20 MB together) are not in this repository. Without them the detector, the demo, typed play and the tests all work, and only the camera commands stop. `scripts/camera/train_reader.py` trains a small `reader.onnx` from drawn tables. The two larger models can't be rebuilt from this repository.

They were trained from scratch on drawn cards and stacks (fonts from Google Fonts, card art under CC0 and MIT), on [poker-cards-cxcvz](https://huggingface.co/datasets/Francesco/poker-cards-cxcvz) and [count-chip-stack](https://universe.roboflow.com/chips-fo7fo/count-chip-stack) (both CC BY 4.0), and over backgrounds from Open Images (CC BY 2.0) and one texture set whose licence is not confirmed.

## How it works

1. The markers give the exact position of the table in every frame, so a bumped phone corrects itself.
2. Each zone is flattened to a top-down picture. One small network finds the corner numbers of cards, another the chips. The spots on the card are then compared with the pattern each rank should have, as a second look.
3. Corners are joined into cards and followed over time. A card counts once, after it has lain there for 0.8 seconds, and is remembered while a hand covers it.
4. Round logic turns cards and chips into bets, hits, doubles, splits and stands.
5. Those events go to the same tracker and detector as typed play.

## Known limits

- One view cannot read stacked chips. A casino table would need a second, low camera.
- At most two hands per spot. A seat is treated as one person.
- A card never seen face up is not counted.
- Suits are not read. They do not matter for the count.
- The card model was trained on generated tables made from openly licensed card art. The chip model was trained on drawn chips only. An unusual deck, or chips with busy patterns, may need more training: `scripts/camera/train_reader.py`.
