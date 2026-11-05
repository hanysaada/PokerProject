"""Optional cross-check of our evaluator against pokerkit (MIT), used only as an oracle.

Not part of the unittest suite and not a project dependency. Run in a throwaway env:
    python3 -m venv /tmp/oracle_venv && /tmp/oracle_venv/bin/pip install pokerkit numpy
    PYTHONPATH=. /tmp/oracle_venv/bin/python tests/external/cross_check_pokerkit.py
"""

import numpy as np
from pokerkit import StandardHighHand

from pokerai import cards
from pokerai.evaluator import eval_hands

N = 20000
rng = np.random.default_rng(11)
deals = np.argsort(rng.random((N, 52)), axis=1)[:, :7]
ours = eval_hands(deals)
theirs = [
    StandardHighHand.from_game(
        "".join(cards.to_str(int(c)) for c in d[:2]),
        "".join(cards.to_str(int(c)) for c in d[2:]),
    )
    for d in deals
]

perm = rng.permutation(N)
bad = 0
for i, j in zip(range(N), perm):
    exp = (theirs[i] > theirs[j]) - (theirs[i] < theirs[j])
    got = int(np.sign(ours[i] - ours[j]))
    bad += exp != got
print(f"pairs compared: {N}, disagreements with pokerkit: {bad}")
