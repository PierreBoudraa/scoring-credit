# Scoring de crédit : quels prêts financer ?

Avec un budget limité, quelles demandes de prêt faut-il accepter ? Ce projet estime le **profit attendu** de chaque prêt, puis mesure en dollars ce que ce choix aurait rapporté sur des prêts réels de LendingClub (États-Unis).

**Démo : https://pierreboudraa.github.io/scoring-credit/**

## Résultat

Test final sur les 283 173 prêts à 36 mois accordés en 2015 (3,6 milliards de dollars). Le modèle n'utilise que ce qu'on savait au 1er janvier 2015. On finance la moitié du montant demandé, avec un coût de l'argent de 4 % par an.

| Méthode de sélection | Rendement net | Gain |
|---|---:|---:|
| Risque le plus faible, selon notre modèle | 2,47 % | 44,8 M$ |
| **Profit attendu, selon notre modèle (règle choisie avant le test)** | **2,16 %** | **39,1 M$** |
| Meilleures notes LendingClub d'abord | 1,75 % | 31,7 M$ |
| Au hasard | 1,27 % | 23,0 M$ |
| Taux les plus élevés d'abord | 0,85 % | 15,4 M$ |

La règle choisie rapporte 7,4 M$ de plus que les notes de LendingClub (0,41 point de rendement, intervalle à 95 % : de 0,18 à 0,63 en rééchantillonnant les mois).

Le rendement net est la valeur actuelle nette sur la durée du prêt, divisée par le capital prêté. Ce n'est pas un taux annuel.

## Ce que le test montre aussi

- **La règle choisie n'était pas la meilleure.** Classer par risque, avec le même modèle, a mieux marché en 2015. La règle avait été fixée sur 2014 et n'a pas été changée après coup.
- **Le risque est sous-estimé** : 12,4 % de défauts prévus, 14,9 % constatés. Les prêts de 2015 ont été plus risqués que les précédents. L'ordre des emprunteurs reste bon dans les dix groupes de risque.
- **Les notes de LendingClub classent un peu mieux les défauts** (AUC 0,679 contre 0,673). L'AUC mesure l'ordre des emprunteurs, pas l'argent gagné.
- **L'avantage n'est pas constant** : il disparaît au 4e trimestre 2015 (1,48 % contre 1,51 %), et il est légèrement négatif en juin, novembre et décembre.
- **Avec un coût de l'argent de 8 %, toutes les méthodes perdent de l'argent.**

## Méthode

**Le problème.** Début 2015, la plupart des prêts récents sont encore en cours : seuls 24 501 prêts sur 337 996 sont terminés. Apprendre sur ces seuls prêts donne un modèle faible (AUC 0,630). Utiliser l'issue finale des autres reviendrait à connaître le futur.

**La solution : un modèle de survie.** La vie du prêt est découpée en 12 trimestres. LightGBM prévoit, pour chaque trimestre, si le prêt continue, fait défaut ou est remboursé en avance. Un prêt en cours sert pour les trimestres déjà observés, ce qui permet d'apprendre sur les 337 996 prêts sans regarder leur avenir.

**Du risque au profit.** Ces probabilités, le taux du prêt, le coût de l'argent et la part récupérée après un défaut donnent le profit attendu par dollar prêté.

**Contre les fuites de données :**

- les variables du modèle sont connues au moment de la demande ; la note et le taux de LendingClub en sont exclus ;
- un défaut n'est déclaré qu'environ 5 mois après le dernier paiement : ce délai est pris en compte ;
- les réglages ont été choisis sur 2014 ([experiences.py](experiences.py)), puis le test sur 2015 a été lancé une fois ([evaluer.py](evaluer.py)) ;
- seuls les prêts accordés jusqu'en 2015 sont gardés, car les plus récents n'étaient pas tous terminés à la date d'extraction des données (2019).

## Limites

- Seuls les prêts acceptés par LendingClub sont connus. Le modèle ne dit rien des demandes refusées.
- Le test porte sur une seule année.
- La méthode a été choisie avec l'issue finale des prêts de 2014, qui n'était pas entièrement connue début 2015. Les taux de défaut et les marges par année avaient aussi été regardés en explorant les données, avant le test.
- La part récupérée après un défaut est estimée sur les vieux prêts, avec des recouvrements dont certains ont pu arriver après 2015. L'effet est limité : avec une part de 0 à 20 % au lieu de 7 %, le rendement va de 2,25 % à 2,01 %.
- Les dates des paiements sont reconstituées à partir des totaux de chaque prêt.
- Le modèle n'a pas été audité pour les discriminations. C'est un projet pédagogique, pas un outil de décision.

## Lancer le projet

Python 3.13, et Node.js pour le test du calcul JavaScript.

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux et macOS : source .venv/bin/activate
pip install -r requirements.txt
```

Télécharger `accepted_2007_to_2018Q4.csv.gz` depuis [Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club) et le placer dans `data/raw/`. Les données ne sont pas dans ce dépôt.

```bash
python preparer.py       # SQL (DuckDB) : CSV -> data/prets.parquet
python experiences.py    # choix de la méthode sur 2014 (plus de 10 minutes)
python evaluer.py        # test final sur 2015
python exporter.py       # modèle et résultats pour la démo
python -m pytest
```

Pour voir la démo, ouvrir `docs/index.html` dans un navigateur. Le modèle y est recalculé en JavaScript, sans serveur ; un test vérifie que les résultats sont les mêmes qu'en Python.

## Fichiers

| Fichier | Rôle |
|---|---|
| [sql/prets.sql](sql/prets.sql) | une ligne par prêt : ce qu'on savait à la demande, puis ce qui s'est passé |
| [modele.py](modele.py) | modèle de survie et calcul du profit |
| [politiques.py](politiques.py) | méthodes de sélection comparées |
| [resultats/](resultats/) | résultats chiffrés et modèle entraîné |
| [docs/](docs/) | démo |
