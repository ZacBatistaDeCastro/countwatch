# Assumptions and design choices

Written 23 December 2026. Nothing here was checked against real players.

## Choices, and why

| The obvious way | What was done | Why |
|---|---|---|
| Aim for 100% accuracy | Best catch rate at no more than 1% false alarms per player session, with a stricter 0.1% line as well. The line in use is a little stricter than 1% needs | A counter who never sees a good count bets like everyone else, so 100% is not reachable. At 1% most alerts can still be wrong when counters are rare. |
| Correlate bets with the count | Compare the real count with 256 counts from shoes that were never dealt | Bets and counts both drift slowly, so a plain correlation often matches by luck. |
| Alert if bets follow the count | Remove the effect of wins, losses, streaks and shoe depth first | Otherwise some betting systems look like counting. |
| Use bet size and spread as evidence | Spread is shown to the operator but does not raise the score | In a development test it caught under 1 point more counters at the 1% line and about 6 more at the 0.1% line. But players who copy a counter's swings at random then set off about 5% false alarms instead of 1%. |
| 6 decks, stands on soft 17 only | Added soft-17-hit shoes, two-deck, eight-deck and deeper-cut games | The base game is mostly high-limit in Las Vegas. The favourable versions are where counters go. |
| Any machine learning model | A weighted sum of nine numbers, with a neural network that only advises | Boosted trees were tried. They caught 2 points more at the 1% line, none at the 0.1% line, and cannot give the operator simple reasons. The network alone gave 7% false alarms on unfamiliar players, so it may only mark players whose score is already worth watching. |
| Unreadable cards count towards depth | They do not | If a card is hidden, the best estimate of the true count divides by the decks we have not read. This is shown by simulation in the tests. |

## About the players

- No labelled recording of real counters was found. Every catch rate is against counters written for this project.
- The mix of ordinary players is a guess. Awkward types (systems, slow hunch bettors) are over-represented on purpose.
- "Tens due" players bet more after a round with few tens. They follow a crude one-round count without meaning to. The detector allows for one round of memory and for the previous bet. Two types were added in version 0.4: "card memory" players, whose hunch fades over several rounds (2% of ordinary players, a guess), and "doublers". Card memory players are still flagged <!--fig memory_flagged-->4%<!--/fig--> of the time, and that counts as a false alarm here.
- Counters make mistakes: some miscount, skip index plays, limit how fast bets rise, add cover bets, play two spots, or leave at bad counts. How often is a guess.
- Counters use soft-17-stand index numbers in every game. Soft-17-hit tables differ slightly.
- Bet ramps follow published advice, up to 1-12.
- Table limits: a counter's top bet is never cut off by the maximum.

## About the table

- Each player keeps one identity for the session. Seat changes and hats are the casino's problem to solve before this system sees them.
- The hole card is seen when it is turned over. The burn card is not seen.
- Wins and losses are worked out from the cards seen, not from chips paid.
- A lone player who sits out would stop the game, so lone counters do not leave at bad counts.

## About the second opinion

- It was trained elsewhere in this project, on random players from this simulator. This repository holds its weights, not its training code.
- It never raises an alert. It marks a player "review first" once the score reaches 50, so its mistakes cost a reviewer a glance and not a false alarm.
- It cannot explain itself, which is the main reason it is kept out of the score.

## About the long-run edge

- It is worked out from the player's usual bet at each count, how often each count comes up, what a count is worth under the table's rules, and the player's mistakes. Tonight's wins and losses are not used.
- "Beats the house" means any edge above zero, however small in money.
- A mistake is charged what that very play loses, worked out card by card for a shoe that never runs down, on the size of bet it was made on: up to the player's average bet, or above it. A play neither basic strategy nor the count asks for loses 1% of the bet for each count it is off.
- A misread card can make a sound play look like a blunder, about once in 130 plays in simulation with 1 card in 100 misread, and the program allows for once in 170. So after 180 plays a single mistake is charged about a fifth, two about half, and eight or more nearly in full, and no play is charged more than half a bet. The price is that a player who truly makes a few mistakes reads slightly too well.
- Insurance is charged by habit: how often the player takes it when the count says no, at 1.2% of the bet for each count below 3. Someone with the habit is credited in the same way above 3. In an early round or two the habit is a guess from very few offers.
- Rules nobody gave are not trusted. `manual`, `live`, `camera` and `footage` play by the `home_2d` rules without `--rules`, but then no alert is called a winner or a loser. A blackjack that pays 6 to 5 and not 3 to 2 moves the edge by 1.4%.
- A counter can bet small on a first visit and earn the note. The case file keeps each visit's alert, its name and its edge.

## About repeat visits

- The same id means the same person. The case file cannot tell when that is wrong. Seats such as P1 are kept apart for each recording until someone says who sat there.
- People keep their habits between visits. In the test only the luck changes.
- The case file's weights and lines were fitted on version 0.3 players by a separate piece of work, and were not refitted. The version here gives the same scores on the cases compared, and was then tested on new people.
- One case file holds betting numbers under an id, with no face or name. It still describes a person, so it needs a retention limit and legal advice. `--forget` deletes an id.

## About camera errors

- A live table skips an event it cannot use, warns the operator and carries on. Skipped cards make the count less certain.

- In the error grid, errors are independent from card to card. The worst case and the four drifting faults are not.
- Every rank is one card in thirteen. A rank more than 4 standard deviations away from that is taken as a reading fault, and the count is corrected. By chance this happens for a moment in about 4% of perfect sessions. Staff are warned only at 5 standard deviations, which did not happen in 600 perfect sessions.
- No insurance event means insurance was declined, also on a feed that cannot see it. Leaving those decisions out was tried on 7,200 sessions: 91% instead of 89% of counters caught, but 1.8% instead of 1.2% false alarms. Declining at a high count is what clears many ordinary players.
- The dealer follows the house rules every time. A dealer who seems not to is taken as a card read wrongly. If the rules are entered wrongly (for example, whether the dealer hits soft 17), good readings will look like faults.
- Once the cards read pass the cut card by 30, a shuffle was missed or the shuffle point is set wrong. Rounds are shown but not scored until the next shuffle, and the program says how many and which `--dealt` would fit. Where the times of play are given by hand or confirmed after `autosetup`, no shuffle can have been missed, so every round is scored until the decks run out.
- Three quarters of bet errors are one chip too many or too few. The rest are a wrong colour (a factor of 2 or 5).
- Actions such as hit, stand and insurance are always read correctly. Real cameras will get some of these wrong.
- Tall stacks are the hardest to read, and a counter's big bets are tall stacks. When the unread bets come mostly at good counts (at least 3, more than one in five, and twice as often as at other counts), nobody is cleared and no alert is turned into a note. Bets missed by chance are missing at every count, so they don't set this off.

## About the camera reader

- One overhead camera, four printed markers, chips flat and side by side. Colours are matched to values in the layout.
- A seat is a person. The camera never looks at faces, so if two people swap seats it does not know.
- Hits, stands, doubles and splits are worked out from cards and chips. Insurance is worked out from chips added while the dealer shows an ace. Surrender is not seen.
- A shuffle is seen from the printed shuffle marker. Without it the count carries on until it passes the cut card, and then scoring stops.
- A bet is what lies in the chip box when the first card comes out.

## Thresholds

- "Session" means 60 to 400 rounds. Longer sessions give more chances for a false alarm.
- The three groups of simulated players (fitting, setting the threshold, testing) never share a random seed. They do share the same player types, so the test is easier than reality.
- No alert is possible before 20 rounds watched and 5 bets. "No sign of counting" is not shown until a player has at least 50 hands over four shoes, with some good counts. It does not clear anyone.
- The alert line asks for more evidence early in a session and less later. This catches more counters for the same false alarm rate, but alerts come slightly later.
