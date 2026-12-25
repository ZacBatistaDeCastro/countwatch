# What the camera models were trained on

Six small networks in `countwatch/camera/`, all trained from scratch. None has seen a film of a real casino or a real player.

| File | Finds | Trained on |
|---|---|---|
| `cards.onnx` | card corners | drawn cards, a set of photographed cards, photos as backgrounds |
| `reader.onnx` | chips lying flat | tables drawn by code |
| `stacks.onnx` | chips in a stack seen from the side | photographed and drawn stacks, photos as backgrounds |
| `ladder.onnx` | whether a find is a stack, and how many chips | photographed and drawn stacks, photos as backgrounds |
| `bets.onnx` | chips in a pile seen from above | chips drawn by code (`scripts/camera/count_chips/`) |
| `piles.onnx` | which part of the picture belongs to which chip of a pile | chips drawn by code (`scripts/camera/count_chips/crops/`) |

## Credits

- **`stacks.onnx`** and **`ladder.onnx`** contain weights trained on [count-chip-stack](https://universe.roboflow.com/chips-fo7fo/count-chip-stack) by chips-fo7fo (Roboflow Universe), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Images were cropped, stretched and recombined.
- **`cards.onnx`** contains weights trained on [poker cards](https://huggingface.co/datasets/Francesco/poker-cards-cxcvz) by Roboflow 100, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Labels were corrected and images cropped.
- **`cards.onnx`, `stacks.onnx` and `ladder.onnx`** contain weights trained on photos from Open Images, 1,250 in all, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/), cropped and recoloured. Every photo and its author: [open_images_photos.csv](credits/open_images_photos.csv).
- **`cards.onnx`** was trained partly on card art by Arrian Purcell (MIT License, Copyright (c) 2016 Arrian Purcell) and Webisso (MIT License, Copyright (c) 2026 Webisso LLC). The licence text is the same as in [LICENSE](../LICENSE), under those copyright lines. Other card art is CC0: austingabriel, letele, safeacid, stewbyte, woodcut and Adrian Kennard.
- **`reader.onnx`** was drawn with card art by [Adrian Kennard](https://www.me.uk/cards/) (CC0) and 44 font families from Google Fonts (OFL 1.1 and Apache 2.0).
- Lettering for `cards.onnx`: [card_reader_fonts.csv](credits/card_reader_fonts.csv), and DejaVu Sans. No font files are shipped.

## How good they are

Mostly measured on drawn pictures, so expect less on a real table.

- **Cards:** on 4,160 small, blurry drawn cards 97.5% were read right, on 4,160 clear ones 99.6%. On photos of one real table, 442 of 452, with 39 cards seen that weren't there.
- **Flat chips:** 103 of 103 bets right on five drawn films with ordinary chips, two of them in strong glare. Of 47 small, half-covered chips on five real photos it found 32. When two values look alike in the light, the bet is left unread instead of guessed. A table with white and very pale grey chips leaves most bets unread.
- **Stacks from the side:** 405 of 440 stacks (92%) counted exactly on the chip set it was trained on. That is a little flattering, as the score was seen while the rules were chosen. Of 23 stacks of chips it had never seen, 12. It saw a pile in 28 of 240 photos without chips, so trust it only inside a known betting spot.
