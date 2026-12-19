"""Prépare la table des prêts avec DuckDB :  python preparer.py  ->  data/prets.parquet"""
import os

import duckdb

RACINE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(RACINE, "data", "raw", "accepted_2007_to_2018Q4.csv.gz")
BRUT = os.path.join(RACINE, "data", "raw", "accepted.parquet")
PRETS = os.path.join(RACINE, "data", "prets.parquet")


def main():
    con = duckdb.connect()
    con.execute("SET memory_limit = '2GB'")
    con.execute("SET preserve_insertion_order = false")
    if not os.path.exists(BRUT):  # le CSV compressé est lent à relire : on le convertit une fois
        con.execute(f"COPY (SELECT * FROM read_csv('{CSV}', all_varchar = true, header = true)) "
                    f"TO '{BRUT}' (FORMAT parquet, COMPRESSION zstd)")
    with open(os.path.join(RACINE, "sql", "prets.sql"), encoding="utf-8") as f:
        con.execute(f.read(), {"source": BRUT})
    con.execute(f"COPY (SELECT * FROM prets ORDER BY mois_accord, id) TO '{PRETS}' (FORMAT parquet)")
    print(con.sql("SELECT count(*) AS prets, min(mois_accord) AS debut, max(mois_accord) AS fin, "
                  "round(avg(defaut), 4) AS taux_defaut FROM prets"))


if __name__ == "__main__":
    main()
