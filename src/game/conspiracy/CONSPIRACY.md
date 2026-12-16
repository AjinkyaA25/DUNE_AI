# Dune: Imperium – Conspiracy in the engine

Play it: `setup_game(num_players=4, use_bloodlines=True, use_conspiracy=True)`
(`cs_edicts=True` adds the Imperial Edict module, `cs_stoneburners=False` removes
Stoneburners). In the browser: New game → tick **Conspiracy**.

Code: `cards.py` (all card data), `rules.py` (`gs.cs`, every rule + hook),
`leaders.py` (the 6 Leaders). Engine hooks in `src/game/gameState.py` are marked
`Conspiracy` / `self.cs`. Tests: `tests/test_conspiracy.py`.

## Sources
* Rulebook: `DUNE_IMPERIUM_CONSPIRACY_Rulebook.pdf` (16 pages).
* Card text: dunecardshub.com (Conspiracy, 128 entries). Cards whose text the
  site does not transcribe were read from the card images: the 6 Leaders,
  25 Imperial Edicts, Conspirator, Eliminate and Impersonate, Fremkites,
  Inner Sanctum. Icon key in `cards.py`.

## What is modelled
VP goal (10 from 0 with 4 players, 11 from 1 with 2–3), the Conspiracy Draft
(2-player variant too), Conspiracy cards (immediate = spice, ongoing = flipped
chips, endgame-playable cards), chips (all 7 kinds + the 2 starting chips),
the Conspiracy icon (new chip OR flip one free), Imperial Keep, Graft (pairs
offered as one Agent move; either card's icons; both Agent boxes), ongoing
Agent boxes (Guild Negotiator, Sway of the Guild, Master Scheme, Qizara
Tafwid, Master Researcher, Tleilaxu Geneticist, Second Sight, Unstoppable
Crusade), "when this card is discarded", the Conspirator reserve (8),
Stoneburners, Imperial Edicts (immediate / ongoing / missions), all 6 Leaders.

## Not modelled / simplifications
* **Raids** (as asked): "complete a raid" does nothing, raid counts are 0,
  raid-only Conspiracy cards (Military Domination, Spice Raider) are left out,
  Stoneburners only refresh the Imperium Row.
* Card counts: the box has 46 Imperium / 16 Intrigue cards; the site lists 38
  Imperium names (5 marked x2 = 43 cards) and 12 Intrigues (1 copy each).
* Chip bank mix: the rulebook doesn't give it; assumed 5 water, 5 spice,
  5 Solari, 5 swords, 5 persuasion, 6 "acquire two cards", 5 "lose two troops".
* Imperial Edict I vs II: taken as the site's numbering (1–9 = I, 10–25 = II).
* "Lose a troop" costs (chips, Voice Unleashed, Edicts) take garrison troops
  first, then the Conflict.
* Endgame: endgame-playable Conspiracy cards still in hand are played
  automatically when they score (flipping resource chips as needed).
* Circle of Conspirators: with a High Council seat acquired cards always go on
  top of the deck (the card says "may").
* Unseen Hand: the giver picks the opponent and Faction.
* Apply Pressure: Solari for cards already acquired this turn + each later
  acquisition this turn.
* Overthrow Mode and the Immortality/Rise of Ix-only cards are not included.
