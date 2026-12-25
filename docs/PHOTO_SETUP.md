# Set up your own chips and deck from photos

The camera does not need to know your chips in advance. Show it photos of them, say what each is worth, and it reads your table.

## Do it

1. `pip install -r requirements-camera.txt`.
2. `python -m countwatch setup` and open the address it prints.
3. **Chips.** One value at a time: type what it is worth, choose the photos, press Add. The page marks every chip it found.
4. **Deck.** Lay out ace to king of one suit, in any order, not touching. One photo with a red suit, one with a black suit.
5. **Try it** with a photo you did not use for setup.

It is all saved as you go in `table.json`. Then:

```
python -m countwatch camera film.mp4 --table table.json     # score the players, using your chips
python -m countwatch bet stack.jpg --table table.json       # read one bet from the side, stacks included
```

Without the page: `python -m countwatch setup table.json --top 25=green.jpg --side 25=green_side.jpg --deck spades.jpg`

## Photos that work

- **On the real table, in the light it is used in, on the same camera if you can.** This matters most. If the light changes in the evening, add a second photo of every value in that light. Don't do it for some values only.
- From above: a few chips lying flat, not touching. This is the view of the camera over the table.
- From the side: a stack of 3 to 10, the camera low and looking down only a little, about 20 degrees. Above 30 degrees chips get miscounted. This is for `bet`, and later for a second, low camera.
- Photograph **every** value in play. A chip that was left out is often reported as unknown, but it can be taken for the one most like it.
- JPEG or PNG. The page also takes whatever else your browser can open.

- One kind of chip per photo. A stray chip of a clearly different colour is left out, but from the side a stray one of a similar colour (navy among light blue) is not noticed and is learned with the rest.

A bet with a chip that matches no photo is left out of the player's record and reported. It is not guessed.

The page tells you when two values look too alike, in the photos or as soon as the light changes a little (white and grey, for example), when a photo shows two kinds of chip, when a value lacks a photo from one side, and which rank of the deck is misread. A deck that fails can't be repaired with photos: use another one, or better light.

## Results

On photos not used to build it, except where it says so. Public photo sets, not casino tables. The pass marks were set before building: 80% of photos fully right for test A, 95% of bets for test D.

| | Test | Result | Version 0.9 |
|---|---|---|---|
| A | Chips lying flat, first blind test: 18 photos of a student project, set up from one photo per chip taken in daylight | Every chip right in 12 of 18. **Missed the 80% mark** | 7 of 18 |
| A, fresh | 7 more photos of the same chips, after one fix | 6 of 7. 53 chips: none misnamed, 1 unknown, 1 not seen | 3 of 7 |
| B | Stacks from the side, whole photos, 3 setup photos per chip | 98.0% to 99.9% of chips named right, also when set up on one table and tested on another | Can't read stacks |
| B, counting | The same, 440 stacks, nobody saying where the stack is or how big | 92% counted exactly. The first version managed 80% | Can't read stacks |
| C | Deck photo: one real, 40 drawn | All 41 read right, no false warning | Needed a fixed order and markers |
| D | Drawn video, chips in colours it was never shown, 6 films | 83 of 88 bets right (94%). **Just missed the 95% mark**: 72 of 72 in five films, 11 of 16 in the sixth | 11 of 88 |

**These figures can't be repeated from this repository.** The photo sets and the scripts that scored them are not in it.

**How to read this**

- In the sixth film of D the setup photos were tinted differently from the film, and one chip was often called unknown. Four of the 5 bets it missed were reported as unread and left out. The fifth was read too low, 1 instead of 3, with a confidence of 0.57: two of its chips went down in the last half second before the first card. That has nothing to do with the photos, and the rule for it is unchanged from version 0.9. Three of the films were run before the last fixes and three, that one included, after them.
- In the first row, three of its photos were taken in yellow evening light and the setup photo in daylight. Most chips in them were reported as unknown, some misnamed. The three others missed a white chip on pale wood. That led to one change, naming a chip by its nearest photo alone, so that photos in a second light help. The second row is a fresh check after it, on only 7 photos.
- The stack photos come from the same chip set the stack model was trained on. Finding chips and the model's colour guess profit from that. Telling the two blues apart does not: the model knows only one blue.
- Six stacks in that public set carry a wrong label (navy marked light blue, purple marked black or navy, gold marked black). Checked by eye and corrected before scoring.
- **Counting is not improved by photos.** About one stack in twelve is still counted wrong, nearly always by one chip, mostly stacks of ten and more.
- No drawn deck was misread in the photo test, so the warning for a misread rank is tested only with made-up readings.
- If exactly two ranks are read as each other, the deck check cannot see it.

## How it works

Both chip models find a chip whatever its colour. Only the naming is replaced. A small cut-out of each photographed chip is kept in the table file. A new chip is compared with every cut-out: how much of each colour it shows, and how alike the model's own guess is. For chips seen from above the print counts too: the spots on the rim, the rings and the number, turned until they fit best. It settles between values whose colours are close, such as white and grey, because light changes a chip's colour but not its print. The nearest cut-out gives the value. Each one is also remembered darker and brighter, because colours look greyer in a dark picture. Nothing is trained.
