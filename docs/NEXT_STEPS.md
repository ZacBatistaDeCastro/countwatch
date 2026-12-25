# Next steps

In order.

1. **Run the home test, stage 1** ([HOME_TESTING.md](HOME_TESTING.md)). An evening with two decks and the [recorder page](record.html), no camera. Add the result with `python -m countwatch trial`, so the results view starts to fill.
2. **Get real play with known answers.** This is the biggest gap. Options: record friends following the bet card or ask a casino for a few reviewed cases. About 300 ordinary sessions with no false alarm are needed before "1%" means anything outside the simulator.
3. **Try the camera reader on a real table.** It gets about 1% of the cards wrong, or less, in four of the five films of real games it has read in full, and 3.7% in the fifth. Bets are read well only in the two films it was tuned on ([LIVE_VIDEO.md](LIVE_VIDEO.md)), and it has never seen your table. Film two decks at home and measure it with `scripts/evaluate_cards.py`. If it misreads your deck, the corner pictures from that film are the best training data.
4. **Read stacked chips.** `--stacked` reads piles from the camera that also reads the cards, and is often one chip off on tall or mixed piles. A second camera, low at the side, sees every chip's edge. `bet` already reads stacks in a photo taken from there ([PHOTO_SETUP.md](PHOTO_SETUP.md)); it is not joined to the live run yet.
5. **Retune on real players.** Replace the guessed mix of ordinary players, then reset the threshold with `scripts/train.py`.

## Known holes worth fixing later

- A camera fault that changes direction during a session. The deck check pools all shoes, which hides it.
- Player cards misread while the dealer's are read well. The dealer check cannot see that.
- Teams: only the lone "big player" is modelled. Signals between players are not.
- One player using several identities, or two sharing one.
- A loyalty card shared by a counter and an innocent person. The case file would mix them, and this was not tested.
- Shuffle tracking and hole carding do not follow the count and are invisible here.
