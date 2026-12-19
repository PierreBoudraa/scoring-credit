"""Le calcul JavaScript de la démo doit donner exactement les mêmes résultats que Python."""
import json
import os
import shutil
import subprocess
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
import exporter  # noqa: E402
import modele as M  # noqa: E402


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js absent")
def test_javascript_identique_a_python(tmp_path):
    rng = np.random.default_rng(0)
    n = 200
    p = pd.DataFrame({v: np.exp(rng.uniform(0, 12, n)).round(2) for v in M.NUMERIQUES})
    for v in ("fico", "taux_endettement", "utilisation_renouvelable"):
        p[v] = rng.uniform(0, 850 if v == "fico" else 100, n).round(1)
    p = p.mask(rng.random(p.shape) < 0.1)  # des valeurs manquantes
    for v, valeurs in M.CATEGORIES.items():
        p[v] = rng.choice(valeurs, n)
    taux = rng.uniform(5, 28, n)
    booster = lgb.Booster(model_file=os.path.join(RACINE, "resultats", "modele.txt"))
    h = M.risques(booster, p)
    dossiers = [{k: (None if pd.isna(v) else v) for k, v in ligne.items()} for ligne in p.to_dict("records")]
    entree = tmp_path / "entree.json"
    entree.write_text(json.dumps({"modele": exporter.exporter_modele(booster), "dossiers": dossiers, "taux": list(taux)}))
    script = f"""const S = require({json.dumps(os.path.join(RACINE, "docs", "score.js"))});
      const e = JSON.parse(require("fs").readFileSync({json.dumps(str(entree))}));
      console.log(JSON.stringify(e.dossiers.map((d, i) => {{ const h = S.risques(e.modele, d);
        return [S.probabiliteDefaut(h), S.vanAttendue(h, e.taux[i], 0.04, 0.07)]; }})));"""
    sortie = np.array(json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout))
    np.testing.assert_allclose(sortie[:, 0], M.probabilite_defaut(h), atol=1e-6)
    np.testing.assert_allclose(sortie[:, 1], M.van_attendue(h, taux, 0.04, 0.07), atol=1e-6)
