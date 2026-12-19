"""
Modèle de survie à temps discret, pour prévoir le risque ET le profit d'un prêt à 36 mois.

À une date de décision donnée, la plupart des prêts récents sont encore en cours. On découpe la vie
de chaque prêt en 12 trimestres et on apprend, pour chaque trimestre, la probabilité qu'un prêt encore
vivant fasse défaut ou soit remboursé par anticipation. Un prêt en cours compte pour les trimestres
déjà observés : on n'utilise ni son issue future, ni l'hypothèse qu'il se terminera bien.
"""
import os

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

RACINE = os.path.dirname(os.path.abspath(__file__))
PRETS = os.path.join(RACINE, "data", "prets.parquet")
NUMERIQUES = ["montant", "revenu_annuel", "montant_sur_revenu", "taux_endettement", "anciennete_emploi",
              "revenu_verifie", "fico", "age_credit_mois", "retards_2ans", "mois_depuis_retard",
              "demandes_credit_6mois", "comptes_ouverts", "comptes_total", "incidents_publics", "faillites",
              "solde_renouvelable", "utilisation_renouvelable", "comptes_ouverts_24mois",
              "credit_carte_disponible", "utilisation_cartes", "credits_immobiliers", "mois_depuis_demande",
              "age_plus_vieille_carte", "plafond_total", "encours_total"]
CATEGORIES = {"logement": ["PROPRIETAIRE_CREDIT", "PROPRIETAIRE", "LOCATAIRE", "AUTRE"],
              "objet": ["debt_consolidation", "credit_card", "home_improvement", "other", "major_purchase",
                        "small_business", "car", "medical", "moving", "vacation", "house", "wedding",
                        "renewable_energy", "educational"]}
VARIABLES = NUMERIQUES + list(CATEGORIES)
DUREE, TRIMESTRES = 36, 12
# Un prêt n'est déclaré en défaut qu'environ 5 mois après le dernier paiement (120 à 150 jours de retard)
DELAI_DEFAUT = 5
PARAMETRES = {"objective": "multiclass", "num_class": 3, "learning_rate": 0.05, "num_leaves": 8,
              "min_child_samples": 500, "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1,
              "lambda_l2": 10, "verbose": -1, "seed": 0, "num_threads": 4}


def charger():
    prets = duckdb.sql(f"SELECT * FROM '{PRETS}' ORDER BY mois_accord, id").df()
    prets["mois_accord"] = pd.to_datetime(prets["mois_accord"])
    return prets


def matrice(prets, avec_taux=False):
    x = prets[NUMERIQUES].astype("float32")
    for nom, valeurs in CATEGORIES.items():
        x[nom] = pd.Categorical(prets[nom], categories=valeurs).codes.astype("int16")
    if avec_taux:
        x["taux"] = prets["taux"].astype("float32")
    return x


def trimestres_observes(prets, date):
    """Ce qu'on savait à `date`, une ligne par prêt et par trimestre : (position du prêt, trimestre, issue),
    avec issue = 0 (toujours en cours), 1 (défaut) ou 2 (remboursé avant terme).

    On ne garde que les trimestres entièrement observés, délai de déclaration des défauts compris. Sinon,
    les défauts d'un trimestre entamé seraient comptés alors que les prêts sains ne le seraient pas encore."""
    date = pd.Timestamp(date)
    age = ((date.year - prets.mois_accord.dt.year) * 12 + date.month - prets.mois_accord.dt.month).to_numpy()
    observes = np.clip((age - DELAI_DEFAUT) // 3, 0, TRIMESTRES)
    mois = prets.mois_payes.to_numpy()
    issue = np.where(prets.defaut == 1, 1, np.where((prets.rembourse == 1) & (mois < DUREE - 1), 2, 0))
    fin = np.minimum(mois // 3, TRIMESTRES - 1)
    issue = np.where(fin < observes, issue, 0)
    lignes = np.where(issue > 0, fin + 1, observes)
    pos = np.repeat(np.arange(len(prets)), lignes)
    trim = np.arange(len(pos)) - np.repeat(np.cumsum(lignes) - lignes, lignes)
    return pos, trim, np.where(trim == lignes[pos] - 1, issue[pos], 0)


def entrainer(prets, date, tours=300, avec_taux=False, parametres=None):
    """Apprend sur les prêts accordés avant `date`, avec ce qu'on savait à `date`."""
    prets = prets[prets.mois_accord < pd.Timestamp(date)].reset_index(drop=True)
    pos, trim, y = trimestres_observes(prets, date)
    x = matrice(prets, avec_taux).iloc[pos].reset_index(drop=True)
    x["trimestre"] = trim.astype("int16")
    donnees = lgb.Dataset(x, y, categorical_feature=list(CATEGORIES), free_raw_data=True)
    return lgb.train({**PARAMETRES, **(parametres or {})}, donnees, tours)


def risques(modele, prets, avec_taux=False):
    """Probabilités par trimestre, forme (prêts, 12, 2) : défaut et remboursement anticipé, si encore vivant."""
    x = matrice(prets, avec_taux)
    sortie = np.empty((len(x), TRIMESTRES, 2), dtype="float32")
    for t in range(TRIMESTRES):
        x["trimestre"] = np.int16(t)
        sortie[:, t] = modele.predict(x)[:, 1:]
    return sortie


def probabilite_defaut(h):
    """Probabilité de défaut sur toute la vie du prêt."""
    survie = np.cumprod(1 - h.sum(axis=2), axis=1)
    avant = np.concatenate([np.ones((len(h), 1)), survie[:, :-1]], axis=1)
    return (avant * h[:, :, 0]).sum(axis=1)


# ------------------------------------------------------------------ argent

def van_reelle(prets, cout_annuel):
    """Valeur actuelle nette réalisée, par dollar prêté. Mensualités régulières puis solde au dernier
    paiement ; le recouvrement arrive après la déclaration du défaut."""
    i = (1 + cout_annuel) ** (1 / 12) - 1
    n = np.maximum(prets.mois_payes.to_numpy(), 1)
    paye, m = prets.paiements.to_numpy(), prets.mensualite.to_numpy()
    regulier = np.minimum(m, paye / n)
    solde = paye - regulier * (n - 1)
    annuite = (n - 1) if i == 0 else (1 - (1 + i) ** -(n - 1.0)) / i
    valeur = regulier * annuite + solde * (1 + i) ** -n.astype(float)
    valeur = valeur + prets.recouvrement_net.to_numpy() * (1 + i) ** -(n + DELAI_DEFAUT + 1.0)
    return valeur / prets.finance.to_numpy() - 1


def van_attendue(h, taux, cout_annuel, recuperation):
    """Valeur actuelle nette attendue, par dollar prêté, d'après les risques trimestriels.
    `recuperation` : part du capital restant dû récupérée après un défaut."""
    r = np.asarray(taux, dtype=float) / 1200
    i = (1 + cout_annuel) ** (1 / 12) - 1
    m = r / (1 - (1 + r) ** -DUREE)
    reste = lambda k: ((1 + r) ** DUREE - (1 + r) ** k) / ((1 + r) ** DUREE - 1)
    vivant, total = np.ones(len(r)), np.zeros(len(r))
    for t in range(TRIMESTRES):
        d, a = h[:, t, 0], h[:, t, 1]
        mensualites = [(1 + i) ** -(3 * t + j) for j in (1, 2, 3)]
        defaut = recuperation * reste(3 * t + 1) * (1 + i) ** -(3 * t + 1 + DELAI_DEFAUT + 1) + m * mensualites[0]
        anticipe = m * mensualites[0] + (m + reste(3 * t + 2)) * mensualites[1]
        total += vivant * (d * defaut + a * anticipe + (1 - d - a) * m * sum(mensualites))
        vivant = vivant * (1 - d - a)
    return total - 1


def recuperation_observee(prets, date):
    """Part du capital restant dû récupérée sur les défauts déjà connus à `date` et assez anciens."""
    date = pd.Timestamp(date)
    connus = prets[(prets.mois_accord < date - pd.DateOffset(months=DUREE)) & (prets.defaut == 1)]
    du = (connus.finance - connus.principal_rembourse).sum()
    return float(connus.recouvrement_net.sum() / du)
