import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# 1. CHARGEMENT DES COMPOSANTS IA
model = joblib.load('models/mufid_churn_model.joblib')
features = joblib.load('models/model_features.joblib')

st.set_page_config(page_title="MUFID - Intelligence Client", layout="wide")

st.title("🛡️ MUFID UNION : Système de Prévention de l'Attrition")
st.markdown("Ce système utilise l'IA pour transformer les données bancaires en décisions stratégiques.")

# 2. CHARGEMENT ET PRÉPARATION DES DONNÉES
df = pd.read_csv('data/mufid_advanced_data.csv')

# Simulation des agences pour l'analyse macro (si non présentes dans le CSV)
if 'Agence' not in df.columns:
    agences_liste = ['Yaoundé-Centre', 'Douala-Akwa', 'Bafoussam', 'Bamenda', 'Garoua']
    df['Agence'] = [agences_liste[i % 5] for i in range(len(df))]

# --- SECTION 1 : VUE D'ENSEMBLE ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Membres Analysés", len(df))
col2.metric("Risque Moyen", f"{df['Churn'].mean()*100:.1f}%")
col3.metric("Solde Moyen (FCFA)", f"{df['Solde_Actuel_FCFA'].mean():,.0f}")
col4.metric("Inactivité > 30j", len(df[df['Derniere_Activite_Jours'] > 30]))

# --- SECTION 2 : IMPACT FINANCIER GLOBAL (Idée 1 - Analyse Macro) ---
# Calcul de la perte potentielle par ligne (Solde x Risque)
df['Perte_Potentielle'] = df['Solde_Actuel_FCFA'] * df['Churn'] 

st.divider()
st.subheader("💰 Analyse de l'Exposition Financière")
col_a, col_b = st.columns([1, 2])

with col_a:
    total_risque = df['Perte_Potentielle'].sum()
    st.metric("Masse Monétaire à Risque", f"{total_risque:,.0f} FCFA", delta="Global", delta_color="inverse")
    st.write("Ce montant représente le cumul des dépôts des clients identifiés comme étant en phase de départ.")

with col_b:
    perte_par_agence = df.groupby('Agence')['Perte_Potentielle'].sum().reset_index()
    fig_perte = px.bar(perte_par_agence, x='Agence', y='Perte_Potentielle', 
                       title="Perte Potentielle par Agence",
                       color_discrete_sequence=['#e74c3c'])
    st.plotly_chart(fig_perte, width='stretch')

# --- SECTION 3 : SIMULATEUR DE RISQUE INDIVIDUEL (Idée 1 - Analyse Micro) ---
st.divider()
st.subheader("🔍 Simulateur de Risque & Conseil Stratégique")
st.info("Modifiez les paramètres pour évaluer l'impact financier d'un membre spécifique.")

with st.container():
    c1, c2, c3, c4 = st.columns(4)
    age = c1.number_input("Âge du membre", 18, 90, 35)
    anc = c2.number_input("Ancienneté (Mois)", 1, 300, 24)
    solde = c3.number_input("Solde Actuel (FCFA)", 0, 10000000, 250000)
    var_solde = c4.slider("Variation Solde (3 derniers mois %)", -1.0, 1.0, -0.1)

    c5, c6, c7, c8 = st.columns(4)
    nb_trans = c5.number_input("Transactions (30j)", 0, 100, 5)
    recency = c6.number_input("Dernière activité (Jours)", 0, 365, 10)
    app = c7.selectbox("Utilise App Mobile ?", [0, 1], format_func=lambda x: "Oui" if x==1 else "Non")
    incident = c8.selectbox("Incident de Paiement ?", [0, 1], format_func=lambda x: "Oui" if x==1 else "Non")

# Prédiction via le modèle chargé
input_data = pd.DataFrame([[age, anc, solde, var_solde, nb_trans, recency, app, incident]], columns=features)
prediction_proba = model.predict_proba(input_data)[0][1]

# Calculs financiers individuels
perte_indiv = solde * prediction_proba
cout_retention = solde * 0.05 # Estimation : 5% du solde pour retenir le client

st.write(f"### Probabilité de départ : `{prediction_proba*100:.1f}%`")

m1, m2 = st.columns(2)
with m1:
    st.metric("Valeur à Risque", f"{perte_indiv:,.0f} FCFA", delta="-Risque", delta_color="inverse")
with m2:
    st.info(f"💡 **Conseil Rétention :** Un budget de **{cout_retention:,.0f} FCFA** (avantages, crédits) est justifiable pour sauver ce compte.")

if prediction_proba > 0.5:
    st.error("🚨 ALERTE : Risque élevé. Ce membre nécessite une intervention immédiate.")
else:
    st.success("✅ STABLE : Le comportement du membre est conforme aux profils fidèles.")

# --- SECTION 4 : VISUALISATION COMPORTEMENTALE ---
st.divider()
st.subheader("📊 Cartographie du Comportement Client")
fig_scat = px.scatter(df, x="Derniere_Activite_Jours", y="Variation_Solde_3M", 
                 color="Churn", size="Solde_Actuel_FCFA",
                 title="Relation Récence / Décapitalisation / Churn",
                 color_continuous_scale='RdYlGn_r')
st.plotly_chart(fig_scat, width='stretch')