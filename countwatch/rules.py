"""Table rules and Vegas presets."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace


@dataclass(frozen=True)
class Rules:
    decks: int = 6
    penetration: float = 0.75
    dealer_hits_soft_17: bool = False
    blackjack_pays: float = 1.5
    double_after_split: bool = True
    resplit_aces: bool = True
    late_surrender: bool = True
    max_hands: int = 4
    burn_cards: int = 1
    min_bet: int = 25
    max_bet: int = 5000
    assumed: bool = False         # nobody has said that these are the table's rules

    def __post_init__(self):
        for name, default in type(self).__dataclass_fields__.items():
            value, kind = getattr(self, name), type(default.default)
            if type(value) is not kind and not (kind is float and type(value) is int):
                raise ValueError(f"rule {name} cannot be {value!r}")
        if not 1 <= self.decks <= 8:
            raise ValueError("decks must be between 1 and 8")
        if not 0.2 <= self.penetration <= 0.95:
            raise ValueError("penetration must be between 0.2 and 0.95")

    def to_dict(self) -> dict:
        return asdict(self)

    def with_(self, **kw) -> "Rules":
        return replace(self, **kw)


# What a table must say about itself before anyone can work out who beats it.
EDGE_RULES = ("decks", "dealer_hits_soft_17", "blackjack_pays", "double_after_split", "resplit_aces", "late_surrender")

# "Favourable" presets are the ones a counter would look for.
PRESETS: dict[str, Rules] = {
    # The base case. In Las Vegas this is mostly a high-limit game.
    "vegas_6d_s17": Rules(min_bet=50),
    # The usual 3:2 shoe that hits soft 17, with and without the better options.
    "strip_6d_h17": Rules(dealer_hits_soft_17=True, min_bet=25),
    "vegas_6d_h17": Rules(dealer_hits_soft_17=True, resplit_aces=False, late_surrender=False, min_bet=25),
    "vegas_8d_h17": Rules(decks=8, dealer_hits_soft_17=True, resplit_aces=False, late_surrender=False, min_bet=15),
    # Counter-friendly: deep cut card, every player option open.
    "favourable_6d_deep": Rules(penetration=0.85, min_bet=50),
    "favourable_2d_s17": Rules(decks=2, penetration=0.70, min_bet=50),
    "vegas_2d_h17": Rules(decks=2, penetration=0.60, dealer_hits_soft_17=True, resplit_aces=False,
                          late_surrender=False, min_bet=25),
    "favourable_1d": Rules(decks=1, penetration=0.60, dealer_hits_soft_17=True, double_after_split=False,
                           resplit_aces=False, late_surrender=False, min_bet=25),
    "home_2d": Rules(decks=2, penetration=0.75, min_bet=1, max_bet=100, burn_cards=0),
}


def named_rules(name: str | None) -> Rules:
    """A preset by name. Without a name, the home game, marked as assumed."""
    return PRESETS[name] if name else PRESETS["home_2d"].with_(assumed=True)
