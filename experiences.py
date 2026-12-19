"""
Choix de la méthode, sur les prêts de 2014 (décision au 1er janvier 2014). Les prêts de 2015, réservés au
test final, ne sont jamais lus ici :  python experiences.py  ->  resultats/experiences.json
"""
import json
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

import modele as M
import politiques as P

DATE, COUT, BUDGET = "2014-01-01", 0.04, 0.5
DOSSIER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultats")


def binaire(prets, tours=300):
    donnees = lgb.Dataset(M.matrice(prets), prets.defaut, categorical_feature=list(M.CATEGORIES))
    p = {**M.PARAMETRES, "objective": "binary"}
    del p["num_class"]
    return lgb.train({**p, "min_child_samples": 200}, donnees, tours)


def x_logistique(prets):
    x = M.matrice(prets)[M.NUMERIQUES]
    for c in ("revenu_annuel", "solde_renouvelable", "credit_carte_disponible", "plafond_total", "encours_total"):
        x[c] = np.log1p(x[c].clip(lower=0))
    return pd.concat([x, pd.get_dummies(prets[list(M.CATEGORIES)], dtype="float32").reindex(
        columns=[f"{c}_{v}" for c, vs in M.CATEGORIES.items() for v in vs], fill_value=0)], axis=1)


def main():
    prets = M.charger()
    prets = prets[prets.mois_accord < "2015-01-01"].reset_index(drop=True)
    passe = prets[prets.mois_accord < DATE].reset_index(drop=True)
    valid = prets[prets.mois_accord >= DATE].reset_index(drop=True)
    termines = passe[passe.mois_accord < pd.Timestamp(DATE) - pd.DateOffset(months=M.DUREE + M.DELAI_DEFAUT)]
    y, vanr, poids = valid.defaut.to_numpy(), M.van_reelle(valid, COUT), valid.finance.to_numpy()
    lignes, h_de = [], {}

    def noter(nom, score, proba=True, accepte=None, n=None):
        ligne = {"modele": nom, "prets_appris": n, "auc": round(roc_auc_score(y, score), 4)}
        if proba:
            ligne |= {"defaut_prevu": round(float(np.mean(score)), 4), "defaut_reel": round(float(y.mean()), 4)}
        if accepte is not None:
            ligne |= {"part_acceptee": round(float(accepte.mean()), 4),
                      "van_M$": round(float((vanr * poids)[accepte].sum() / 1e6), 2),
                      "van_pct": round(float(np.average(vanr[accepte], weights=poids[accepte]) * 100), 2)}
        lignes.append(ligne)
        print(ligne, flush=True)

    noter("Tout accepter", np.zeros(len(y)), False, np.ones(len(y), bool))
    noter("Sous-grade LendingClub", valid.sous_grade.rank(method="dense"), False)
    noter("Taux LendingClub", valid.taux, False)
    noter("Prêts terminés seulement", binaire(termines).predict(M.matrice(valid)), n=len(termines))
    noter("Issue finale des prêts en cours (utilise le futur)", binaire(passe).predict(M.matrice(valid)), n=len(passe))
    rec = M.recuperation_observee(passe, DATE)

    logit = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, max_iter=500))
    logit.fit(x_logistique(termines), termines.defaut)
    noter("Régression logistique, prêts terminés", logit.predict_proba(x_logistique(valid))[:, 1], n=len(termines))

    for nom, avec_taux, tours, params in [
            ("Survie", False, 300, {}), ("Survie, 600 tours", False, 600, {}),
            ("Survie, grands arbres", False, 300, {"num_leaves": 31}),
            ("Survie + taux LendingClub", True, 300, {}), ("Survie + taux, grands arbres", True, 300, {"num_leaves": 31})]:
        h = M.risques(M.entrainer(passe, DATE, tours, avec_taux, params), valid, avec_taux)
        h_de[nom] = h
        noter(nom, M.probabilite_defaut(h), True, M.van_attendue(h, valid.taux, COUT, rec) > 0, len(passe))

    scores = P.classements(valid, h_de["Survie"], h_de["Survie + taux LendingClub"], COUT, rec)
    rendement = {nom: round(P.courbe(s, poids, vanr, [BUDGET])[0], 2) for nom, s in scores.items()}
    print(rendement)

    os.makedirs(DOSSIER, exist_ok=True)
    with open(os.path.join(DOSSIER, "experiences.json"), "w", encoding="utf-8") as f:
        json.dump({"methodes": lignes, "rendement_pct_moitie_du_budget": rendement}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
