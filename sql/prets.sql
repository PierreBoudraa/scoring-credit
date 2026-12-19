-- Une ligne par prêt à 36 mois accordé jusqu'à fin 2015 : ce qu'on savait à la demande, puis ce qui s'est passé.
-- Après 2015, une partie des prêts n'est pas terminée à la date d'extraction (mars 2019) : on ne les garde pas.
CREATE OR REPLACE TABLE prets AS
WITH brut AS (
    SELECT *,
        strptime(issue_d, '%b-%Y')::DATE                  AS mois_accord,
        try_strptime(last_pymnt_d, '%b-%Y')::DATE         AS mois_dernier_paiement,
        try_strptime(earliest_cr_line, '%b-%Y')::DATE     AS premier_credit
    FROM read_parquet($source)
    WHERE issue_d IS NOT NULL AND trim(term) = '36 months'
)
SELECT
    id::BIGINT AS id,
    mois_accord,

    -- ------------------------------------------------ connu au moment de la demande
    loan_amnt::DOUBLE                                                   AS montant,
    try_cast(annual_inc AS DOUBLE)                                      AS revenu_annuel,
    loan_amnt::DOUBLE / nullif(try_cast(annual_inc AS DOUBLE), 0)       AS montant_sur_revenu,
    CASE WHEN try_cast(dti AS DOUBLE) BETWEEN 0 AND 100 THEN dti::DOUBLE END AS taux_endettement,
    CASE emp_length WHEN '< 1 year' THEN 0 WHEN '10+ years' THEN 10
         ELSE try_cast(regexp_extract(emp_length, '\d+') AS INT) END    AS anciennete_emploi,
    CASE home_ownership WHEN 'MORTGAGE' THEN 'PROPRIETAIRE_CREDIT' WHEN 'OWN' THEN 'PROPRIETAIRE'
         WHEN 'RENT' THEN 'LOCATAIRE' ELSE 'AUTRE' END                  AS logement,
    purpose                                                             AS objet,
    (verification_status <> 'Not Verified')::INT                        AS revenu_verifie,
    try_cast(fico_range_low AS DOUBLE)                                  AS fico,
    date_diff('month', premier_credit, mois_accord)                     AS age_credit_mois,
    try_cast(delinq_2yrs AS DOUBLE)                                     AS retards_2ans,
    try_cast(mths_since_last_delinq AS DOUBLE)                          AS mois_depuis_retard,
    try_cast(inq_last_6mths AS DOUBLE)                                  AS demandes_credit_6mois,
    try_cast(open_acc AS DOUBLE)                                        AS comptes_ouverts,
    try_cast(total_acc AS DOUBLE)                                       AS comptes_total,
    try_cast(pub_rec AS DOUBLE)                                         AS incidents_publics,
    try_cast(pub_rec_bankruptcies AS DOUBLE)                            AS faillites,
    try_cast(revol_bal AS DOUBLE)                                       AS solde_renouvelable,
    try_cast(replace(revol_util, '%', '') AS DOUBLE)                    AS utilisation_renouvelable,
    -- renseignés par LendingClub à partir de 2012 seulement
    try_cast(acc_open_past_24mths AS DOUBLE)                            AS comptes_ouverts_24mois,
    try_cast(bc_open_to_buy AS DOUBLE)                                  AS credit_carte_disponible,
    try_cast(bc_util AS DOUBLE)                                         AS utilisation_cartes,
    try_cast(mort_acc AS DOUBLE)                                        AS credits_immobiliers,
    try_cast(mths_since_recent_inq AS DOUBLE)                           AS mois_depuis_demande,
    try_cast(mo_sin_old_rev_tl_op AS DOUBLE)                            AS age_plus_vieille_carte,
    try_cast(tot_hi_cred_lim AS DOUBLE)                                 AS plafond_total,
    try_cast(tot_cur_bal AS DOUBLE)                                     AS encours_total,

    -- ------------------------------------------------ décision de LendingClub (références, pas des variables du modèle)
    sub_grade                                                           AS sous_grade,
    try_cast(replace(int_rate, '%', '') AS DOUBLE)                      AS taux,
    installment::DOUBLE                                                 AS mensualite,

    -- ------------------------------------------------ connu après : jamais dans les variables
    (loan_status LIKE '%Charged Off' OR loan_status = 'Default')::INT   AS defaut,
    (loan_status LIKE '%Fully Paid')::INT                               AS rembourse,
    coalesce(date_diff('month', mois_accord, mois_dernier_paiement), 0) AS mois_payes,
    funded_amnt::DOUBLE                                                 AS finance,
    total_pymnt::DOUBLE - recoveries::DOUBLE                            AS paiements,
    recoveries::DOUBLE - collection_recovery_fee::DOUBLE                AS recouvrement_net,
    total_rec_prncp::DOUBLE                                             AS principal_rembourse
FROM brut
WHERE mois_accord < DATE '2016-01-01';
