import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_enhanced_data(n=1000):
    np.random.seed(42)
    data = {
        'Client_ID': range(1001, 1001 + n),
        'Age': np.random.randint(18, 75, n),
        'Anciennete_Mois': np.random.randint(1, 120, n),
        'Solde_Actuel_FCFA': np.random.uniform(5000, 2000000, n),
        'Variation_Solde_3M': np.random.uniform(-0.5, 0.2, n), # Baisse ou hausse du solde
        'Nb_Transactions_30J': np.random.randint(0, 30, n),
        'Derniere_Activite_Jours': np.random.randint(0, 90, n),
        'Utilise_App_Mobile': np.random.choice([0, 1], n),
        'Incident_Paiement': np.random.choice([0, 1], n, p=[0.9, 0.1])
    }
    
    df = pd.DataFrame(data)
    
    # Logique de Churn réaliste pour l'entraînement
    # Le risque augmente si : Solde baisse ET peu de transactions ET inactif
    df['Churn'] = ((df['Variation_Solde_3M'] < -0.2) & 
                   (df['Derniere_Activite_Jours'] > 30) | 
                   (df['Incident_Paiement'] == 1)).astype(int)
                   
    df.to_csv('data/mufid_advanced_data.csv', index=False)
    print("✅ Jeu de données avancé généré dans data/mufid_advanced_data.csv")

generate_enhanced_data()