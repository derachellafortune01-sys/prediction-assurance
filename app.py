"""
🏥 Application Streamlit - Prédiction d'Assurance Véhicule
TP2 IIA S6 - Modèles ML d'Ensemble
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
import warnings
warnings.filterwarnings('ignore')

# Configuration
st.set_page_config(page_title="🚗 Prédiction Assurance", page_icon="🚗", layout="wide")

# Style CSS simplifié
st.markdown("""
<style>
    .stApp { font-family: 'Poppins', sans-serif; background: #f5f7fa; }
    .title-gradient { background: linear-gradient(135deg, #00b894, #00cec9); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-weight: 700; font-size: 2rem; }
    .stButton>button { background: linear-gradient(135deg, #00b894, #00cec9); border: none; border-radius: 10px; padding: 10px 20px; }
    div.stMetric { background: white; padding: 15px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
    [data-testid="stMetricValue"] { color: #00b894 !important; }
    #MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# Fonctions utilitaires
@st.cache_data
def load_data(uploaded_file=None):
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    return pd.read_csv('merged_dataset.csv')

def preprocess(df):
    data = df.copy()
    if 'id' in data.columns: data = data.drop('id', axis=1)
    if 'dataset_type' in data.columns: data = data.drop('dataset_type', axis=1)
    return data

def train_model(X, y, model_type='rf'):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    if model_type == 'rf':
        model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, class_weight='balanced', n_jobs=-1)
    elif model_type == 'gb':
        model = GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42)
    else:
        model = VotingClassifier(estimators=[('rf', RandomForestClassifier(n_estimators=100, random_state=42)), ('lr', LogisticRegression(random_state=42))], voting='soft')
    
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)
    y_proba = model.predict_proba(X_test_s)[:, 1]
    
    metrics = {'accuracy': accuracy_score(y_test, y_pred), 'precision': precision_score(y_test, y_pred), 'recall': recall_score(y_test, y_pred), 'f1': f1_score(y_test, y_pred), 'roc_auc': auc(roc_curve(y_test, y_proba)[0], roc_curve(y_test, y_proba)[1])}
    
    return model, scaler, X_test_s, y_test, y_pred, y_proba, metrics

# Sidebar
st.sidebar.markdown("### 🚗 AUTO-ASSUR")

# Upload de fichier
st.sidebar.markdown("### 📁 Données")
uploaded_file = st.sidebar.file_uploader("Importer CSV", type=['csv'])

page = st.sidebar.selectbox("Menu", ["Accueil", "Prédiction", "Analyse"])

# Page Accueil
if page == "Accueil":
    st.markdown("<h1 class='title-gradient'>Prédiction Assurance Véhicule</h1>", unsafe_allow_html=True)
    try:
        df = load_data(uploaded_file)
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Clients", len(df))
        col2.metric("Intéressés", (df['Response']==1).sum())
        col3.metric("Taux", f"{(df['Response']==1).mean()*100:.1f}%")
        
        st.dataframe(df.head(5), width='stretch')
    except Exception as e:
        st.error(f"Erreur: {e}")
        st.info("Veuillez importer un fichier CSV avec les colonnes: Gender, Age, Driving_License, Region_Code, Previously_Insured, Vehicle_Age, Vehicle_Damage, Annual_Premium, Policy_Sales_Channel, Vintage, Response")

# Page Prédiction
elif page == "Prédiction":
    st.markdown("<h1 class='title-gradient'>Prédiction</h1>", unsafe_allow_html=True)
    try:
        df = load_data(uploaded_file)
        
        if 'model' not in st.session_state:
            with st.spinner('Entraînement...'):
                data = preprocess(df)
                le_dict = {}
                for col in data.select_dtypes(include=['object']).columns:
                    le = LabelEncoder()
                    data[col] = le.fit_transform(data[col].astype(str))
                    le_dict[col] = le
                X = data.drop('Response', axis=1)
                y = data['Response']
                
                # Entraîner le modèle et récupérer les résultats
                model, scaler, X_test, y_test, y_pred, y_proba, metrics = train_model(X, y)
                
                # Stocker dans session_state
                st.session_state['model'] = model
                st.session_state['scaler'] = scaler
                st.session_state['le_dict'] = le_dict
                st.session_state['X_columns'] = list(X.columns)
            st.success("Modèle prêt!")
        
        col1, col2 = st.columns(2)
        with col1:
            gender = st.selectbox("Genre", ['Male', 'Female'])
            age = st.number_input("Âge", 18, 100, 35)
            vehicle_age = st.selectbox("Âge Véhicule", ['< 1 Year', '1-2 Year', '> 2 Years'])
            vehicle_damage = st.selectbox("Dommages", ['Yes', 'No'])
        with col2:
            previously_insured = st.selectbox("Déjà Assuré", [0, 1])
            premium = st.number_input("Prime (€)", 1000, 200000, 30000)
            region = st.number_input("Région", 0, 60, 28)
        
        if st.button("Prédire", type="primary"):
            model = st.session_state['model']
            scaler = st.session_state['scaler']
            le_dict = st.session_state.get('le_dict', {})
            
            # Créer les données d'entrée avec toutes les colonnes
            input_dict = {
                'Gender': [gender], 
                'Age': [age], 
                'Driving_License': [1],
                'Region_Code': [region], 
                'Previously_Insured': [previously_insured],
                'Vehicle_Age': [vehicle_age], 
                'Vehicle_Damage': [vehicle_damage],
                'Annual_Premium': [premium], 
                'Policy_Sales_Channel': [26], 
                'Vintage': [200]
            }
            input_data = pd.DataFrame(input_dict)
            
            # Encoder les colonnes catégorielles
            for col in input_data.columns:
                if col in le_dict:
                    try:
                        input_data[col] = le_dict[col].transform([input_data[col].iloc[0]])[0]
                    except:
                        input_data[col] = 0
            
            # Faire la prédiction
            input_scaled = scaler.transform(input_data)
            pred = model.predict(input_scaled)[0]
            prob = model.predict_proba(input_scaled)[0]
            
            if pred == 1:
                st.markdown(f"### ✅ Intéressé! (Prob: {prob[1]*100:.1f}%)")
            else:
                st.markdown(f"### ❌ Non Intéressé (Prob: {prob[0]*100:.1f}%)")
    except Exception as e:
        st.error(f"Erreur: {e}")
        st.info("Veuillez importer un fichier CSV avec les colonnes nécessaires")

# Page Analyse
elif page == "Analyse":
    st.markdown("<h1 class='title-gradient'>Analyse</h1>", unsafe_allow_html=True)
    try:
        df = load_data(uploaded_file)
        
        tab1, tab2 = st.tabs(["Distribution", "Corrélation"])
        
        with tab1:
            if 'Response' in df.columns:
                fig = px.pie(df, names=df['Response'].map({0: 'Non', 1: 'Oui'}), title="Réponse")
                st.plotly_chart(fig, width='stretch')
        
        with tab2:
            data_corr = df.copy()
            for col in data_corr.select_dtypes(include=['object']).columns:
                data_corr[col] = LabelEncoder().fit_transform(data_corr[col])
            corr = data_corr.corr()
            fig = go.Figure(data=go.Heatmap(z=corr.values, x=corr.columns, y=corr.columns, colorscale='Teal'))
            st.plotly_chart(fig, width='stretch')
    except Exception as e:
        st.error(f"Erreur: {e}")
        st.info("Veuillez importer un fichier CSV avec les colonnes nécessaires")
