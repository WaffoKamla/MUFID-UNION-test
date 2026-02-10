import pandas as pd

# 1. Chargement des données
df = pd.read_csv('data/mufid_solde_data.csv')

# --- Simulation d'une colonne "Agence" pour la démo BI ---
# (On affecte au hasard 5 agences de la MUFID)
agences = ['Yaoundé-Centre', 'Douala-Akwa', 'Bafoussam', 'Bamenda', 'Garoua']
df['Agence'] = [agences[i % 5] for i in range(len(df))]

print("=== 📊 RAPPORT D'EXPLORATION BI - MUFID UNION ===")

# 2. Statistiques sur les Soldes
moyenne_solde = df['Solde_Moyen_FCFA'].mean()
solde_max = df['Solde_Moyen_FCFA'].max()
print(f"\n💰 ANALYSE DES SOLDES :")
print(f"- Solde moyen par client : {moyenne_solde:,.0f} FCFA")
print(f"- Solde maximum identifié : {solde_max:,.0f} FCFA")

# 3. Répartition des crédits par Agence (Ce que tes chefs veulent voir)
print(f"\n🏦 RÉPARTITION DES CRÉDITS PAR AGENCE :")
credit_par_agence = df.groupby('Agence')['A_de_Credit_En_Cours'].sum()
print(credit_par_agence)

# 4. Corrélation entre Solde et Churn (Attrition)
print(f"\n📉 ANALYSE DE L'ATTRITION (CHURN) :")
churn_par_agence = df.groupby('Agence')['Churn'].mean() * 100
print("Taux d'attrition moyen par agence (%) :")
print(churn_par_agence)

# 5. Identification des clients prioritaires (Solde > 1M et risque de Churn)
print(f"\n⚠️ ALERTES CLIENTS VIP À RISQUE :")
vip_a_risque = df[(df['Solde_Moyen_FCFA'] > 1000000) & (df['Churn'] == 1)]
print(f"- Nombre de clients VIP risquant de partir : {len(vip_a_risque)}")

# Optionnel : Sauvegarder ce rapport propre pour la présentation
# df.to_csv('data/mufid_reporting_bi.csv', index=False)