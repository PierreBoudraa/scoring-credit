"""
Test final sur les prêts de 2015, avec ce qu'on savait au 1er janvier 2015. Les choix ci-dessous ont été
figés sur 2014 (experiences.py) :  python evaluer.py  ->  resultats/test_2015.json et resultats/modele.txt
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import modele as M
import politiques as P
from experiences import DOSSIER, binaire

DATE, COUT, BUDGET = "2015-01-01", 0.04, 0.5
PRINCIPALE = "Profit attendu (notre modèle)"
COUTS = [0.0, 0.02, 0.04, 0.06, 0.08]
PARTS = [round(0.05 * k, 2) for k in range(1, 21)]


def finances(score, finance, part):
    ordre = np.lexsort((np.random.default_rng(0).random(len(score)), -np.asarray(score, dtype=float)))
    choisis = np.zeros(len(score), bool)
    choisis[ordre[:np.searchsorted(np.cumsum(finance[ordre]), part * finance.sum() * (1 - 1e-12)) + 1]] = True
    return choisis


def intervalle_ecart(a, b, van, finance, mois, tirages=5000):
    """Écart de rendement (en points) entre deux sélections : intervalle à 95 % en rééchantillonnant les mois d'accord.
    Les prêts d'un même mois subissent la même conjoncture : les tirer un par un donnerait un intervalle trop étroit."""
    s = [np.bincount(mois, v, 13)[1:] for v in (a * van * finance, a * finance, b * van * finance, b * finance)]
    k = np.random.default_rng(0).integers(0, 12, (tirages, 12))
    ga, fa, gb, fb = (x[k].sum(axis=1) for x in s)
    return [round(float(v), 2) for v in np.percentile((ga / fa - gb / fb) * 100, [2.5, 97.5])]


def main():
    prets = M.charger()
    passe = prets[prets.mois_accord < DATE].reset_index(drop=True)
    test = prets[prets.mois_accord >= DATE].reset_index(drop=True)
    rec = M.recuperation_observee(passe, DATE)
    seul = M.entrainer(passe, DATE)
    h_seul = M.risques(seul, test)
    h_taux = M.risques(M.entrainer(passe, DATE, avec_taux=True), test, avec_taux=True)
    pd_seul, pd_taux = M.probabilite_defaut(h_seul), M.probabilite_defaut(h_taux)

    termines = passe[passe.mois_accord < pd.Timestamp(DATE) - pd.DateOffset(months=M.DUREE + M.DELAI_DEFAUT)]
    auc = {nom: round(roc_auc_score(test.defaut, s), 4) for nom, s in {
        "Prêts terminés seulement": binaire(termines).predict(M.matrice(test)),
        "Sous-grade LendingClub": test.sous_grade.rank(method="dense"),
        "Survie (notre modèle)": pd_seul, "Survie + taux LendingClub": pd_taux}.items()}

    decile = pd.qcut(pd_seul, 10, labels=False)
    calibration = [{"prevu": round(float(pd_seul[decile == d].mean()), 4),
                    "reel": round(float(test.defaut[decile == d].mean()), 4)} for d in range(10)]

    finance, defaut = test.finance.to_numpy(), test.defaut.to_numpy()
    courbes = {}
    for cout in COUTS:
        van = M.van_reelle(test, cout)
        courbes[str(cout)] = {nom: [round(x, 3) for x in P.courbe(s, finance, van, PARTS)]
                              for nom, s in P.classements(test, h_seul, h_taux, cout, rec).items()}
    van = M.van_reelle(test, COUT)
    scores = P.classements(test, h_seul, h_taux, COUT, rec)
    choix = {nom: finances(s, finance, BUDGET) for nom, s in scores.items()}
    selection = {nom: {"rendement_pct": round(float(np.average(van[c], weights=finance[c]) * 100), 2),
                       "gain_M$": round(float((van * finance)[c].sum() / 1e6), 1),
                       "taux_defaut": round(float(defaut[c].mean()), 4), "taux_moyen": round(float(test.taux[c].mean()), 2),
                       "avantage_du_modele_ic95": intervalle_ecart(choix[PRINCIPALE], c, van, finance,
                                                                  test.mois_accord.dt.month.to_numpy())}
                 for nom, c in choix.items()}
    trimestre = test.mois_accord.dt.quarter.to_numpy()
    stabilite = {f"T{t}": {nom: round(float(np.average(van[c & (trimestre == t)], weights=finance[c & (trimestre == t)]) * 100), 2)
                           for nom, c in choix.items()} for t in range(1, 5)}

    resultat = {"decision": DATE, "cout_annuel": COUT, "budget": BUDGET, "prets_test": len(test),
                "prets_appris": len(passe), "prets_termines": len(termines), "capital_demande_M$": round(finance.sum() / 1e6),
                "recuperation": round(rec, 4), "defaut_prevu": round(float(pd_seul.mean()), 4),
                "defaut_reel": round(float(defaut.mean()), 4), "auc": auc, "calibration": calibration,
                "selection": selection, "stabilite": stabilite, "parts": PARTS, "courbes": courbes}
    with open(os.path.join(DOSSIER, "test_2015.json"), "w", encoding="utf-8") as f:
        json.dump(resultat, f, ensure_ascii=False, indent=1)
    seul.save_model(os.path.join(DOSSIER, "modele.txt"))
    print(json.dumps({k: v for k, v in resultat.items() if k not in ("courbes", "parts")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
