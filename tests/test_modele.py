"""Tests sur des prêts fabriqués : découpage dans le temps sans fuite, et calculs d'argent."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import modele as M  # noqa: E402


def pret(accord="2012-01-01", mois_payes=36, defaut=0, rembourse=1, taux=12.0, finance=1000.0, **plus):
    i = taux / 1200
    m = finance * i / (1 - (1 + i) ** -36)
    return {"mois_accord": pd.Timestamp(accord), "mois_payes": mois_payes, "defaut": defaut, "rembourse": rembourse,
            "taux": taux, "mensualite": m, "finance": finance, "paiements": m * mois_payes, "recouvrement_net": 0.0,
            **plus}


def observe(p, date):
    pos, trim, y = M.trimestres_observes(pd.DataFrame([p]), date)
    return list(trim), list(y)


def test_defaut_invisible_avant_sa_declaration():
    p = pret(mois_payes=7, defaut=1, rembourse=0)  # dernier paiement en août 2012, 3e trimestre du prêt
    assert 1 not in observe(p, "2012-10-01")[1]
    assert observe(p, "2013-06-01") == ([0, 1, 2], [0, 0, 1])


def test_l_issue_future_ne_change_rien_a_ce_qu_on_savait():
    base = dict(accord="2012-01-01")
    date = "2013-01-01"
    attendu = observe(pret(**base), date)
    assert observe(pret(**base, mois_payes=20, defaut=1, rembourse=0), date) == attendu
    assert observe(pret(**base, mois_payes=25), date) == attendu


def test_pret_rembourse_a_terme_et_par_anticipation():
    assert observe(pret(), "2020-01-01") == (list(range(12)), [0] * 12)
    assert observe(pret(mois_payes=4), "2020-01-01") == ([0, 1], [0, 2])


def test_pret_trop_recent_sans_ligne():
    assert observe(pret(accord="2012-11-01"), "2013-01-01") == ([], [])


def test_probabilite_de_defaut_sur_la_vie_du_pret():
    h = np.zeros((1, 12, 2))
    h[0, 0, 0], h[0, 1, 0], h[0, 0, 1] = 0.1, 0.5, 0.2
    assert M.probabilite_defaut(h)[0] == pytest.approx(0.1 + 0.7 * 0.5)


@pytest.mark.parametrize("cout", [0.0, 0.04, 0.10])
def test_van_attendue_egale_van_reelle_sans_risque(cout):
    reelle = M.van_reelle(pd.DataFrame([pret()]), cout)[0]
    assert M.van_attendue(np.zeros((1, 12, 2)), [12.0], cout, 0.0)[0] == pytest.approx(reelle, abs=1e-9)


def test_van_nulle_quand_le_cout_egale_le_taux():
    assert M.van_attendue(np.zeros((1, 12, 2)), [12.0], 1.01 ** 12 - 1, 0.0)[0] == pytest.approx(0, abs=1e-9)


def test_van_reelle_d_un_defaut():
    p = pret(mois_payes=10, defaut=1, rembourse=0)
    assert M.van_reelle(pd.DataFrame([p]), 0.0)[0] == pytest.approx(p["mensualite"] * 10 / 1000 - 1)
    p["recouvrement_net"] = 50.0
    assert M.van_reelle(pd.DataFrame([p]), 0.0)[0] == pytest.approx((p["mensualite"] * 10 + 50) / 1000 - 1)


def test_le_risque_diminue_la_valeur_attendue():
    h = np.zeros((2, 12, 2))
    h[1, :, 0] = 0.02
    sans, avec = M.van_attendue(h, [12.0, 12.0], 0.04, 0.07)
    assert avec < sans


def test_aucune_variable_connue_apres_l_accord():
    apres = {"defaut", "rembourse", "mois_payes", "paiements", "recouvrement_net", "principal_rembourse"}
    prix = {"taux", "sous_grade", "mensualite"}  # la note de LendingClub sert de référence, pas de variable
    assert not (apres | prix) & set(M.VARIABLES)
