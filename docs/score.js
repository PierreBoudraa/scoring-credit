// Le modèle de survie, calculé dans le navigateur. Mêmes formules que modele.py (vérifié par tests/test_web.py).
const Score = (() => {
  const TRIMESTRES = 12, DUREE = 36, DELAI_DEFAUT = 5;

  // Arbre : un nombre (feuille) ou [variable, seuil ou liste de catégories, manquant à gauche, gauche, droite]
  function parcourir(noeud, x) {
    while (Array.isArray(noeud)) {
      const [f, seuil, gaucheSiManquant, gauche, droite] = noeud;
      let v = x[f], aGauche;
      if (Array.isArray(seuil)) aGauche = seuil.includes(v);
      else if (v === null || Number.isNaN(v)) aGauche = gaucheSiManquant === null ? 0 <= seuil : gaucheSiManquant;
      else aGauche = Math.fround(v) <= seuil;
      noeud = aGauche ? gauche : droite;
    }
    return noeud;
  }

  // dossier : { variable: valeur } -> [[défaut, remboursement anticipé], ...] pour les 12 trimestres
  function risques(modele, dossier) {
    const x = modele.variables.map(v => (v in modele.categories ? modele.categories[v].indexOf(dossier[v]) : dossier[v] ?? null));
    const iTrim = modele.variables.indexOf("trimestre");
    return Array.from({ length: TRIMESTRES }, (_, t) => {
      x[iTrim] = t;
      const z = [0, 0, 0];
      modele.arbres.forEach((a, k) => { z[k % 3] += parcourir(a, x); });
      const e = z.map(Math.exp), total = e[0] + e[1] + e[2];
      return [e[1] / total, e[2] / total];
    });
  }

  function probabiliteDefaut(h) {
    let vivant = 1, p = 0;
    for (const [d, a] of h) { p += vivant * d; vivant *= 1 - d - a; }
    return p;
  }

  // Valeur actuelle nette attendue, par dollar prêté
  function vanAttendue(h, taux, coutAnnuel, recuperation) {
    const r = taux / 1200, i = (1 + coutAnnuel) ** (1 / 12) - 1;
    const m = r / (1 - (1 + r) ** -DUREE);
    const reste = k => ((1 + r) ** DUREE - (1 + r) ** k) / ((1 + r) ** DUREE - 1);
    let vivant = 1, total = 0;
    h.forEach(([d, a], t) => {
      const w = [1, 2, 3].map(j => (1 + i) ** -(3 * t + j));
      const defaut = recuperation * reste(3 * t + 1) * (1 + i) ** -(3 * t + 1 + DELAI_DEFAUT + 1) + m * w[0];
      const anticipe = m * w[0] + (m + reste(3 * t + 2)) * w[1];
      total += vivant * (d * defaut + a * anticipe + (1 - d - a) * m * (w[0] + w[1] + w[2]));
      vivant *= 1 - d - a;
    });
    return total - 1;
  }

  return { risques, probabiliteDefaut, vanAttendue };
})();
if (typeof module !== "undefined") module.exports = Score;
