"""Prépare le site :  python exporter.py  ->  docs/modele.js (arbres) et docs/donnees.js (résultats du test).
Aucune ligne de prêt n'est publiée : seulement le modèle, des médianes et des agrégats."""
import json
import os

import lightgbm as lgb
import numpy as np

import modele as M

RESULTATS, WEB = os.path.join(M.RACINE, "resultats"), os.path.join(M.RACINE, "docs")


def noeud(n):
    if "split_index" not in n:
        return n["leaf_value"]
    if n["decision_type"] == "==":
        seuil, manquant = [int(v) for v in n["threshold"].split("||")], False
    else:
        seuil, manquant = n["threshold"], n["default_left"] if n["missing_type"] == "NaN" else None
    return [n["split_feature"], seuil, manquant, noeud(n["left_child"]), noeud(n["right_child"])]


def exporter_modele(booster):
    d = booster.dump_model()
    return {"variables": d["feature_names"], "categories": M.CATEGORIES,
            "arbres": [noeud(t["tree_structure"]) for t in d["tree_info"]]}


def ecrire(nom, constante, contenu):
    with open(os.path.join(WEB, nom), "w", encoding="utf-8") as f:
        f.write("// Fichier généré par exporter.py : ne pas modifier à la main.\n"
                f"const {constante} = {json.dumps(contenu, ensure_ascii=False, separators=(',', ':'))};\n")


def main():
    booster = lgb.Booster(model_file=os.path.join(RESULTATS, "modele.txt"))
    ecrire("modele.js", "MODELE", exporter_modele(booster))
    with open(os.path.join(RESULTATS, "test_2015.json"), encoding="utf-8") as f:
        test = json.load(f)

    prets = M.charger()
    recents = prets[prets.mois_accord.dt.year == 2014]  # l'emprunteur de référence : la médiane de 2014
    reference = {v: round(float(recents[v].median()), 4) for v in M.NUMERIQUES}
    reference |= {v: recents[v].mode()[0] for v in M.CATEGORIES} | {"taux": round(float(recents.taux.median()), 2)}

    prets_test = prets[prets.mois_accord.dt.year == 2015]
    van = M.van_attendue(M.risques(booster, prets_test), prets_test.taux, test["cout_annuel"], test["recuperation"])
    ordre = np.argsort(-van)
    capital = np.cumsum(prets_test.finance.to_numpy()[ordre])
    seuils = [round(float(van[ordre][np.searchsorted(capital, part * capital[-1] * (1 - 1e-12))]), 5) for part in test["parts"]]
    ecrire("donnees.js", "DONNEES", {"test": test, "reference": reference, "seuils": seuils})
    for nom in ("modele.js", "donnees.js"):
        print(nom, round(os.path.getsize(os.path.join(WEB, nom)) / 1024), "Ko")
    print(reference, seuils)


if __name__ == "__main__":
    main()
