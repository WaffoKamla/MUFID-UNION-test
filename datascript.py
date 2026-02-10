import pandas as pd
import numpy as np
import os

# 1. Création du dossier data s'il n'existe pas
if not os.path.exists('data'):
    os.makedirs('data')

# 2. Configuration pour la reproductibilité
np.random.seed(42)
n_clients = 1000

# 3. Génération des données fictives
data = {
    'ID_Client': range(1001, 1001 + n_clients),
    'Nom_Client': [f"Client_{i}" for i in range(n_clients)],
    'Age': np.random.randint(18, 75, size=n_clients),
    'Anciennete_Mois': np.random.randint(1, 120, size=n_clients),
    'Solde_Moyen_FCFA': np.random.randint(5000, 2000000, size=n_clients),
    'Nb_Transactions_Mois': np.random.randint(0, 50, size=n_clients),
    'A_de_Credit_En_Cours': np.random.choice([0, 1], size=n_clients, p=[0.7, 0.3]),
    'Retard_Paiement': np.random.choice([0, 1], size=n_clients, p=[0.85, 0.15])
}

df = pd.DataFrame(data)

# 4. Création de la logique de "Churn" (Attrition)
# On définit que le churn est probable si le solde est bas ET que les transactions diminuent
# ou s'il y a des retards de paiement fréquents.
def calculate_churn(row):
    score = 0
    if row['Solde_Moyen_FCFA'] < 50000: score += 30
    if row['Nb_Transactions_Mois'] < 2: score += 40
    if row['Retard_Paiement'] == 1: score += 20
    if row['Anciennete_Mois'] < 6: score += 10
    
    # On ajoute une part d'aléatoire pour le réalisme
    final_prob = min(score + np.random.randint(0, 20), 100)
    return 1 if final_prob > 60 else 0

df['Churn'] = df.apply(calculate_churn, axis=1)

# 5. Sauvegarde en CSV
df.to_csv('data/mufid_solde_data.csv', index=False)

print(f"✅ Succès : Jeu de données généré avec {n_clients} clients dans 'data/mufid_solde_data.csv'")
print(df.head())