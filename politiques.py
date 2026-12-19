"""Avec un budget limité, quels prêts financer ? Chaque politique classe les prêts, on finance du premier au dernier."""
import numpy as np

import modele as M

PARTS = [0.1, 0.25, 0.5, 0.75, 1.0]


def courbe(score, finance, van, parts=PARTS):
    """VAN réalisée (en % du capital) quand on finance `part` du capital demandé, par score décroissant.
    Les ex æquo (une même note LendingClub) sont départagés au hasard, avec une graine fixe."""
    ordre = np.lexsort((np.random.default_rng(0).random(len(score)), -np.asarray(score, dtype=float)))
    capital = np.cumsum(finance[ordre])
    gain = np.cumsum((van * finance)[ordre])
    k = [min(np.searchsorted(capital, part * capital[-1] * (1 - 1e-12)), len(score) - 1) for part in parts]
    return [float(gain[j] / capital[j] * 100) for j in k]


def classements(prets, h_seul, h_taux, cout, recuperation):
    grade = prets.sous_grade.rank(method="dense").to_numpy()
    return {
        "Au hasard": np.zeros(len(prets)),
        "Meilleures notes LendingClub d'abord": -grade,
        "Taux les plus élevés d'abord": prets.taux.to_numpy(),
        "Risque le plus faible (notre modèle)": -M.probabilite_defaut(h_seul),
        "Profit attendu (notre modèle)": M.van_attendue(h_seul, prets.taux, cout, recuperation),
        "Profit attendu (notre modèle + taux)": M.van_attendue(h_taux, prets.taux, cout, recuperation),
    }
