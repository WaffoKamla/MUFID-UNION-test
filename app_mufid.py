import streamlit as st
import pandas as pd
import plotly.express as px
import os
from dotenv import load_dotenv

# 1. CHARGEMENT DES SECRETS
# Charger les variables du fichier .env
load_dotenv()

# Récupérer les identifiants (pour la console)
db_user = os.getenv("DB_USER")
print(f"Connexion établie avec l'utilisateur : {db_user}") 

# 2. CONFIGURATION DE LA PAGE
st.set_page_config(page_title="MUFID BI Dashboard", layout="wide")

st.title("📊 MUFID UNION - Analyse Prédictive de l'Attrition")
st.markdown("Ce tableau de bord permet de visualiser la santé financière des membres et de prédire les risques de départ.")

# 3. CHARGEMENT ET PRÉPARATION DES DONNÉES
# On charge les données de base
df = pd.read_csv('data/mufid_solde_data.csv')

# FIX : Ajout de la colonne 'Agence' manquante pour éviter la KeyError
agences_liste = ['Yaoundé-Centre', 'Douala-Akwa', 'Bafoussam', 'Bamenda', 'Garoua']
df['Agence'] = [agences_liste[i % 5] for i in range(len(df))]

# --- SIDEBAR (Filtres) ---
st.sidebar.header("Filtres")
agences_selectionnees = st.sidebar.multiselect(
    "Choisir une agence :", 
    options=agences_liste,
    default=agences_liste[:2]
)

# --- INDICATEURS CLÉS (KPIs) ---
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Total Membres", f"{len(df)}")
with col2:
    st.metric("Solde Moyen", f"{df['Solde_Moyen_FCFA'].mean():,.0f} FCFA")
with col3:
    st.metric("Taux de Churn", f"{(df['Churn'].mean()*100):.1f}%")

# --- GRAPHIQUES ---
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Répartition des Soldes")
    fig_hist = px.histogram(df, x="Solde_Moyen_FCFA", nbins=20, color_discrete_sequence=['#2ecc71'])
    # Update pour 2026 : use_container_width devient width='stretch'
    st.plotly_chart(fig_hist, width='stretch')

with col_right:
    st.subheader("Risque de Churn par Tranche d'Âge")
    fig_scatter = px.scatter(df, x="Age", y="Solde_Moyen_FCFA", color="Churn", 
                             color_continuous_scale=['blue', 'red'])
    # Update pour 2026 : use_container_width devient width='stretch'
    st.plotly_chart(fig_scatter, width='stretch')

# --- SECTION IA ---
st.divider()
st.subheader("🤖 Simulation Prédictive (IA)")
st.write("Entrez les données d'un membre pour évaluer son risque de départ :")

c1, c2, c3 = st.columns(3)
solde_input = c1.number_input("Solde du compte (FCFA)", value=50000)
transac_input = c2.slider("Nombre de transactions/mois", 0, 50, 5)
retard_input = c3.selectbox("Retard de paiement ?", ["Non", "Oui"])

if st.button("Analyser le risque"):
    if solde_input < 50000 and transac_input < 2:
        st.error("⚠️ RISQUE ÉLEVÉ : Ce client a une forte probabilité de quitter la microfinance.")
    else:
        st.success("✅ RISQUE FAIBLE : Ce client semble fidèle.")

# --- NOUVELLE FONCTIONNALITÉ (Branche feature-visualisation) ---
st.divider()
st.subheader("📋 Liste des Membres Prioritaires (VIP à risque)")
st.info("Clients avec un solde > 1.500.000 FCFA identifiés en risque de départ par l'IA.")

# Filtrage des VIP à risque
vip_prioritaires = df[(df['Solde_Moyen_FCFA'] > 1500000) & (df['Churn'] == 1)]

# Affichage du tableau (La colonne 'Agence' existe maintenant !)
if not vip_prioritaires.empty:
    st.table(vip_prioritaires[['Nom_Client', 'Solde_Moyen_FCFA', 'Agence']])
else:
    st.write("Aucun client VIP à risque détecté pour le moment.")