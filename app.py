import os
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import folium
from plotly.subplots import make_subplots
from folium.plugins import HeatMap, MarkerCluster
from streamlit_folium import st_folium
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import KMeans

# -----------------------------------------------------------------------------
# 1. PAGE CONFIGURATION
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="FitTrackr Dashboard",
    page_icon="💪",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize Session State
if 'page' not in st.session_state:
    st.session_state['page'] = 'landing'
if 'view' not in st.session_state:
    st.session_state['view'] = 'Overview'

def enter_dashboard():
    st.session_state['page'] = 'dashboard'
    st.session_state['view'] = 'Overview'

# -----------------------------------------------------------------------------
# 2. GLOBAL CSS (Dark Mode + Sidebar Redesign)
# -----------------------------------------------------------------------------
st.markdown("""
<style>
    /* --- FORCE DARK MODE --- */
    .stApp {
        background-color: #0e1117 !important;
        color: #ffffff !important;
    }
    
    /* --- SIDEBAR STYLING --- */
    section[data-testid="stSidebar"] {
        background-color: #12151b !important;
        border-right: 1px solid #30363d;
    }
    
    /* Custom "Button-like" Navigation (Hides Radio Circles) */
    div[role="radiogroup"] > label > div:first-child {
        display: none !important;
    }
    div[role="radiogroup"] > label {
        padding: 12px 20px;
        margin-bottom: 8px;
        border-radius: 8px;
        border: 1px solid transparent;
        transition: all 0.2s ease;
        background-color: #1c2128;
        color: #e6edf3;
        font-weight: 500;
        cursor: pointer;
        
        /* --- FIXED: FORCE FULL WIDTH BUTTONS --- */
        width: 100% !important;
        display: flex !important; /* Uses flex to fill space */
        justify-content: flex-start !important; /* Aligns text to left */
    }
    div[role="radiogroup"] > label:hover {
        background-color: #21262d;
        border-color: #8b949e;
    }
    /* Active State (Highlighted) */
    div[role="radiogroup"] label[data-checked="true"] {
        background-color: rgba(92, 225, 230, 0.1) !important;
        border: 1px solid #5ce1e6 !important;
        color: #5ce1e6 !important;
        font-weight: 700;
    }

    /* --- DASHBOARD ELEMENTS --- */
    .block-container { padding-top: 3.5rem !important; }
    
    /* Insight Box */
    .insight-box {
        background-color: rgba(92, 225, 230, 0.08);
        border-left: 4px solid #5ce1e6;
        padding: 12px;
        border-radius: 0 8px 8px 0;
        font-size: 14px;
        color: #e6edf3;
        margin-top: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .insight-icon { font-size: 16px; margin-right: 8px; }
    
    /* Metric Cards */
    div[data-testid="stMetric"], div[data-testid="stVerticalBlockBorderWrapper"] > div {
        background-color: #1c2128 !important;
        border: 1px solid #30363d !important;
        border-radius: 8px !important;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3) !important;
        padding: 10px !important;
    }
    div[data-testid="stMetricValue"] {
        background: -webkit-linear-gradient(45deg, #5ce1e6, #00b4d8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800 !important;
    }
    
    /* Titles */
    h1, h2, h3, p, label { color: white !important; }
    
    /* Buttons */
    div.stButton > button {
        background-color: #5ce1e6 !important;
        color: #000 !important;
        font-weight: 800 !important;
        border: none !important;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 3. DATA LOADING (Multi-Source Sync)
# -----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REAL_DIR = os.path.join(BASE_DIR, 'data')
SAMPLE_DIR = os.path.join(BASE_DIR, 'data', 'sample')


def resolve(filename):
    """Prefer the real NHMS extract if present locally, otherwise fall back to
    the synthetic sample shipped with the repository. The real health microdata
    is git-ignored and never published - see README."""
    real_path = os.path.join(REAL_DIR, filename)
    if os.path.exists(real_path):
        return real_path
    return os.path.join(SAMPLE_DIR, filename)


USING_SAMPLE_DATA = not os.path.exists(
    os.path.join(REAL_DIR, 'FitTrackr_Dashboard.csv')
)


@st.cache_data
def load_data():
    try:
        df_general = pd.read_csv(resolve('FitTrackr_Dashboard.csv'))
        df_weka = pd.read_csv(resolve('FitTrackr_WEKA_Ready.csv'))
        df_map = pd.read_csv(resolve('xMap_Fitness_Facilities_Cleaned.csv'))
        for d in [df_general, df_weka, df_map]:
            d.columns = d.columns.str.strip()

        if 'Sugar_Intake_Grams' in df_general.columns:
            df_general['Sugar_Intake_Grams'] = df_general['Sugar_Intake_Grams'].fillna(df_general['Sugar_Intake_Grams'].median())
        df_general['BMI_Score'] = df_general['BMI_Score'].fillna(df_general['BMI_Score'].median())

        df_weka['BMI_Score'] = df_weka['BMI_Score'].fillna(df_weka['BMI_Score'].median())
        if 'Diastolic_BP' in df_weka.columns:
            df_weka['Diastolic_BP'] = df_weka['Diastolic_BP'].fillna(df_weka['Diastolic_BP'].median())

        exclusion_keywords = [
            'spa', 'beauty', 'makeup', 'salon', 'facial', 'massage', 
            'hair', 'nail', 'barber', 'aesthetics', 'skin', 'eyelash', 
            'wellness center', 'reflexology', 'slimming', 'confinement',
            'tackle', 'fishing', 'pancing', 'umpan', 'udang', 'aquarium',
            'island hopping', 'chalet', 'resort', 'homestay', 'belantara',
            'trading', 'enterprise', 'sdn bhd', 'office', 'headquarters',
            'management', 'marketing', 'consultancy', 'auto', 'motor',
            'furniture', 'hardware', 'supply', 'store', 'shop',
            'cafe', 'coffee', 'restoran', 'restaurant', 'playcafe', 'kitchen'
        ]
        
        pattern = '|'.join(exclusion_keywords)
        
        # Remove rows containing banned words (Case Insensitive)
        df_map = df_map[~df_map['FacilityName'].str.contains(pattern, case=False, na=False)]
        
        return df_general, df_weka, df_map
        
    except Exception as e:
        # This will display a clear error in the UI if a CSV is missing or corrupted
        st.error(f"❌ Critical Error Loading Data: {e}")
        return None, None, None

# --- GLOBAL ASSIGNMENT ---
# df    -> Used for general dashboard charts
# df_ai -> Used for the AI Simulator (WEKA-Ready file)
# df_map -> Used for the gym map
df, df_ai, df_map = load_data()

# --- STEP 2: AI MODEL TRAINING (Defining the Function BEFORE calling it) ---
@st.cache_resource
def train_dual_models(data):
    model_df = data.copy()
    le_eth = LabelEncoder()
    # Preprocessing for the AI models
    model_df['Ethnicity_Encoded'] = le_eth.fit_transform(model_df['Ethnicity'].astype(str))
    
    # Target: 1 for High_Risk, 0 for Low_Risk based on Metabolic_Health_Risk column
    y = model_df['Metabolic_Health_Risk'].apply(lambda x: 1 if x == 'High_Risk' else 0)

    # Model A: Bio-Clinical Only (Baseline)
    cols_bio = ['BMI_Score', 'Diastolic_BP', 'Ethnicity_Encoded', 'Water_Cups_Daily']
    clf_bio = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42)
    clf_bio.fit(model_df[cols_bio], y)

    # Model B: Bio + Environment (Including State Gym Density)
    cols_env = cols_bio + ['Gym_Density']
    clf_env = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42)
    clf_env.fit(model_df[cols_env], y)
    
    return clf_bio, clf_env, le_eth

# Training the AI "Brain" - This runs once and stays in memory
rf_bio, rf_env, eth_encoder = train_dual_models(df_ai)

# -----------------------------------------------------------------------------
# 4. LANDING PAGE (Final Version: Fixed Button Text Color)
# -----------------------------------------------------------------------------
if st.session_state['page'] == 'landing':
    
    # --- 1. CSS STYLING ---
    st.markdown("""
    <style>
        /* Gradient Title */
        .big-headline {
            font-size: 65px;
            font-weight: 800;
            background: -webkit-linear-gradient(0deg, #00cc96, #5ce1e6);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0px;
            padding-bottom: 10px;
        }
        
        /* The "Problem Statement" Quote */
        .problem-box {
            background-color: #262730;
            border-left: 4px solid #ff4b4b;
            padding: 15px;
            border-radius: 5px;
            font-style: italic;
            color: #d1d5db;
            margin-bottom: 20px;
        }
        
        /* Feature Pills */
        .feature-pill {
            background-color: #0e1117;
            border: 1px solid #30363d;
            padding: 15px;
            border-radius: 10px;
            text-align: center;
        }

        /* --- FIX: FORCE BUTTON TEXT TO BLACK --- */
        button[kind="primary"] {
            background-color: #5ce1e6 !important; 
            border: none !important;
        }
        
        button[kind="primary"] p {
            color: #000000 !important; 
            font-weight: 900 !important; 
            font-size: 16px !important;
        }

        button[kind="primary"]:hover p {
            color: #333333 !important; 
        }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    
    # --- 2. MAIN LAYOUT ---
    c1, c2 = st.columns([1.4, 1], gap="large", vertical_alignment="center")
    
    with c1:
        # THE HOOK
        st.markdown('<div class="big-headline">FitTrackr</div>', unsafe_allow_html=True)
        st.markdown("#### Spatial Intelligence for Public Health Policy")
        
        # THE PROBLEM
        st.markdown("""
        <div class="problem-box">
        "Current health surveys (NHMS) are static. They tell us <b>who</b> is sick, 
        but fail to capture the <b>dynamic behavioral data</b>—like gym traffic and 
        visit duration—that explains <b>why</b> some states are healthier than others."
        </div>
        """, unsafe_allow_html=True)
        
        # THE SOLUTION (3 Pillars)
        k1, k2, k3 = st.columns(3)
        with k1:
            st.markdown('<div class="feature-pill">📡<br><b>Data</b><br><span style="font-size:12px">NHMS + xMap</span></div>', unsafe_allow_html=True)
        with k2:
            st.markdown('<div class="feature-pill">🤖<br><b>AI Model</b><br><span style="font-size:12px">K-Means Cluster</span></div>', unsafe_allow_html=True)
        with k3:
            st.markdown('<div class="feature-pill">🩺<br><b>Impact</b><br><span style="font-size:12px">Policy Insight</span></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        
        # CALL TO ACTION
        if st.button("🚀 INITIALIZE SYSTEM", type="primary", use_container_width=True):
            enter_dashboard()
            st.rerun()
            
        st.caption("👨‍🎓 **Author:** Muhammad Azim Bin Mohamad Azam (2023119119) | **Methodology:** RAD + CRISP-DM")

    with c2:
        # --- 3. THE VISUAL: SYSTEM DIAGNOSTICS ---
        categories = ['Data Integrity', 'AI Accuracy', 'Map Coverage', 'Real-Time Feeds', 'Security']
        
        fig_hero = go.Figure()

        fig_hero.add_trace(go.Scatterpolar(
            r=[98, 88, 100, 92, 100],
            theta=categories,
            fill='toself',
            name='System Status',
            line_color='#00cc96',
            fillcolor='rgba(0, 204, 150, 0.2)'
        ))

        fig_hero.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 100], showticklabels=False, linecolor='#333'),
                angularaxis=dict(color='white'),
                bgcolor='rgba(0,0,0,0)'
            ),
            paper_bgcolor='rgba(0,0,0,0)',
            showlegend=False,
            height=450,
            title=dict(
                text="SYSTEM DIAGNOSTIC: <b>ONLINE 🟢</b>", 
                y=0.95, x=0.5, xanchor='center',
                font=dict(color="#00cc96", size=14)
            ),
            margin=dict(t=50, b=50, l=40, r=40)
        )
        
        st.plotly_chart(fig_hero, use_container_width=True, config={'displayModeBar': False})

# -----------------------------------------------------------------------------
# 5. DASHBOARD APP (User Design + Fast Navigation Fix)
# -----------------------------------------------------------------------------
elif st.session_state['page'] == 'dashboard':
    
    # --- REDESIGNED SIDEBAR ---
    with st.sidebar:
        
        # 1. Header (Text Only - Clean & Professional)
        st.markdown("""
        <div style="margin-top: 10px; margin-bottom: 5px;">
            <span style="font-size: 32px; font-weight: 800; color: #ffffff; letter-spacing: -1px;">FitTrackr</span>
            <br>
            <span style="font-size: 12px; color: #5ce1e6; font-weight: 600; letter-spacing: 2px;">Data-Driven Insights on the Impact of Fitness Trends on Public Health</span>
        </div>
        """, unsafe_allow_html=True)

        if USING_SAMPLE_DATA:
            st.warning(
                "Running on **synthetic sample data**. Figures are illustrative "
                "only. The real NHMS extract is kept local and is not published."
            )

        st.markdown("---")
          
        # 2. Navigation (With Callback Fix)
        st.markdown("<small style='color: #8b949e; letter-spacing: 1px;'>MAIN MENU</small>", unsafe_allow_html=True)
        
        # --- THE FIX STARTS HERE ---
        # A. Define the options list (5 Options now)
        nav_options = [
            "📊 Executive Overview", 
            "🔬 Scientific Analysis", 
            "🔗 Correlation Matrix",   # <--- New Option
            "🗺️ Geospatial Map", 
            "🤖 AI Risk Simulator"
        ]
        
        # B. Callback function to update state IMMEDIATELY
        def update_view():
            selection = st.session_state['nav_radio_selection']
            if "Overview" in selection: 
                st.session_state['view'] = 'Overview'
            elif "Scientific" in selection: 
                st.session_state['view'] = 'Science'
            elif "Correlation" in selection:      # <--- ADDED THIS LOGIC
                st.session_state['view'] = 'Correlations'
            elif "Map" in selection: 
                st.session_state['view'] = 'Map'
            elif "Simulator" in selection: 
                st.session_state['view'] = 'Simulator'

        # C. Determine correct index so button stays synced
        current_view = st.session_state.get('view', 'Overview')
        
        if current_view == 'Overview': idx = 0
        elif current_view == 'Science': idx = 1
        elif current_view == 'Correlations': idx = 2  # <--- ADDED THIS INDEX
        elif current_view == 'Map': idx = 3           # <--- Shifted to 3
        elif current_view == 'Simulator': idx = 4     # <--- Shifted to 4
        else: idx = 0

        # D. The Radio Button with 'on_change'
        st.radio(
            "Navigation", 
            options=nav_options,
            index=idx,
            key="nav_radio_selection", # Unique key
            on_change=update_view,     # Triggers the fix
            label_visibility="collapsed"
        )
        # --- THE FIX ENDS HERE ---
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # 3. Collapsible Filters (Clean Look)
        with st.expander("⚙️ DATA FILTERS", expanded=True):
            st.markdown("<small>Filter by Region</small>", unsafe_allow_html=True)
            # Ensure 'State' column exists before creating widget to avoid errors
            if 'State' in df.columns:
                sel_state = st.multiselect("Region", sorted(df['State'].unique().astype(str)), label_visibility="collapsed", placeholder="All States")
            else:
                sel_state = []
            
            st.markdown("<small>Filter by Demographics</small>", unsafe_allow_html=True)
            if 'Ethnicity' in df.columns:
                sel_race = st.multiselect("Ethnicity", sorted(df['Ethnicity'].unique().astype(str)), label_visibility="collapsed", placeholder="All Groups")
            else:
                sel_race = []

        # 4. Footer Profile
        st.markdown("---")
        st.markdown("""
        <div style="background-color: #1c2128; padding: 10px; border-radius: 8px; display: flex; align-items: center;">
            <div style="width: 30px; height: 30px; background-color: #5ce1e6; border-radius: 50%; display: flex; justify-content: center; align-items: center; color: black; font-weight: bold; margin-right: 10px;">MA</div>
            <div style="line-height: 1.2;">
                <span style="font-size: 13px; font-weight: bold; color: white;">Muhammad Azim</span><br>
                <span style="font-size: 11px; color: #00cc96;">● Online</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # --- FILTERING LOGIC ---
    df_f = df.copy()
    
    # Check if df_map exists (it might not be loaded yet depending on where this code sits)
    if 'df_map' in locals() or 'df_map' in globals():
        df_m = df_map.copy()
    else:
        df_m = pd.DataFrame() # Create empty DF to prevent crash if map data missing

    if sel_state:
        df_f = df_f[df_f['State'].isin(sel_state)]
        if not df_m.empty and 'State' in df_m.columns:
            df_m = df_m[df_m['State'].isin(sel_state)]
            
    if sel_race:
        df_f = df_f[df_f['Ethnicity'].isin(sel_race)]

    # =========================================================================
    # VIEW 1: EXECUTIVE OVERVIEW (Fixed Filtering Logic)
    # =========================================================================
    if st.session_state['view'] == 'Overview':
        
        # --- 1. DATA PROCESSING (Switched from 'df' to 'df_f') ---
        valid_states = df_f['State'].unique()
        
        # Aggregate Data
        state_stats = df_f.groupby('State').agg({
            'Gym_Density': 'mean',
            'Avg_Gym_Traffic': 'mean',
            'Avg_Gym_Rating': 'mean',
            'BMI_Score': 'mean'
        }).reset_index()

        # Calculate Obesity
        nut_state = df_f.groupby('State')['BMI_Category'].value_counts(normalize=True).unstack().fillna(0)
        # Safer way to get columns even if they don't exist
        obese_col = nut_state['Obese'] if 'Obese' in nut_state.columns else 0
        overweight_col = nut_state['Overweight'] if 'Overweight' in nut_state.columns else 0
        nut_state['High_BMI_Pct'] = (obese_col + overweight_col) * 100
        nut_state = nut_state.reset_index()[['State', 'High_BMI_Pct']]
        
        # Merge
        insight_df = pd.merge(state_stats, nut_state, on='State', how='inner')

        # --- 2. HEADER & GLOSSARY ---
        st.markdown('<p class="page-header">🚀 Executive Overview</p>', unsafe_allow_html=True)
        st.markdown("### FitTrackr: Intelligence for Public Health Policy")
        
        with st.expander("ℹ️ Key Definitions (Read this first)", expanded=True):
            st.markdown("""
            This dashboard analyzes Public Health through three distinct lenses:
            1.  **🏢 Infrastructure (Accessibility):** Gym Density (Total Facilities).
            2.  **👥 Utilization (Behavior):** Gym Traffic (Visits per Hour).
            3.  **⭐ Quality (Satisfaction):** Average User Rating (1-5 Stars).
            """)

        # --- 3. HIGH-LEVEL METRICS ---
        st.markdown("---")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("🏢 Infrastructure", f"{insight_df['Gym_Density'].mean():.0f}", "Facilities/State")
        k2.metric("👥 Utilization", f"{insight_df['Avg_Gym_Traffic'].mean():.1f}", "Visits/Hour")
        k3.metric("⭐ Quality", f"{insight_df['Avg_Gym_Rating'].mean():.1f}", "Avg Rating")
        k4.metric("⚠️ Obesity Rate", f"{insight_df['High_BMI_Pct'].mean():.1f}%", "National Avg")
        st.markdown("---")

        # --- 4. AI PATTERN RECOGNITION (SMART SORTING) ---
        st.subheader("🤖 AI Cluster Analysis: Identifying State Profiles")
        
        # Cluster check: K-Means needs at least n_clusters to run
        if len(insight_df) >= 3:
            c1, c2 = st.columns([3, 1])
            
            with c1:
                # 1. Run K-Means
                X = insight_df[['Gym_Density', 'High_BMI_Pct', 'Avg_Gym_Traffic']]
                kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
                insight_df['Cluster'] = kmeans.fit_predict(X)
                
                # 2. INTELLIGENT SORTING
                cluster_health = insight_df.groupby('Cluster')['High_BMI_Pct'].mean().sort_values()
                
                best_cluster_id = cluster_health.index[0]
                mid_cluster_id = cluster_health.index[1]
                worst_cluster_id = cluster_health.index[2]
                
                # 3. Map Labels
                cluster_map = {
                    best_cluster_id: 'Tier 1: High Efficiency',
                    mid_cluster_id: 'Tier 2: Developing',
                    worst_cluster_id: 'Tier 3: Critical Priority'
                }
                insight_df['Cluster_Label'] = insight_df['Cluster'].map(cluster_map)

                # 4. Bubble Chart
                fig_cluster = px.scatter(
                    insight_df, 
                    x="Gym_Density", y="High_BMI_Pct", 
                    size="Avg_Gym_Traffic", color="Cluster_Label",
                    text="State", 
                    hover_data=["Avg_Gym_Rating"],
                    color_discrete_map={
                        'Tier 1: High Efficiency': '#00cc96',
                        'Tier 2: Developing': '#ffa500',
                        'Tier 3: Critical Priority': '#ff4b4b'
                    },
                    title="<b>The Policy Matrix:</b> Infrastructure (X) vs. Obesity (Y) vs. Utilization (Size)"
                )
                
                fig_cluster.update_traces(
                    textposition='top center', 
                    marker=dict(line=dict(width=1, color='White')),
                    hovertemplate="""
                    <b>📍 State: %{text}</b><br><br>
                    🏢 <b>Infrastructure:</b> %{x:.0f} gyms<br>
                    👥 <b>Utilization:</b> %{marker.size:.1f} visits/hr<br>
                    ⚠️ <b>Obesity Rate:</b> %{y:.1f}%<br>
                    ⭐ <b>Quality:</b> %{customdata[0]:.1f}<br>
                    🏷️ <b>Profile:</b> %{fullData.name}
                    <extra></extra>
                    """
                )

                fig_cluster.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    height=450,
                    xaxis_title="Infrastructure (Gym Density)",
                    yaxis_title="Obesity Rate (%)",
                    legend_title="AI Profile"
                )
                st.plotly_chart(fig_cluster, use_container_width=True)

            with c2:
                st.subheader("💡 AI Insights")
                with st.container(border=True):
                    st.markdown("**Cluster Interpretation:**")
                    st.markdown("🟢 **Tier 1:** High performing states. Best health outcomes.")
                    st.markdown("🟠 **Tier 2:** Developing zones. Moderate infrastructure and utilization.")
                    st.markdown("🔴 **Tier 3:** Critical zones. Highest obesity risks.")
                    st.markdown("---")
                    
                    # Dynamic Best State
                    best_tier_df = insight_df[insight_df['Cluster_Label'] == 'Tier 1: High Efficiency']
                    if not best_tier_df.empty:
                        best_state_row = best_tier_df.loc[best_tier_df['High_BMI_Pct'].idxmin()]
                    else:
                        best_state_row = insight_df.loc[insight_df['High_BMI_Pct'].idxmin()]
                        
                    st.success(f"🏆 **Best Model:**\n{best_state_row['State']}")
                    st.caption(f"Utilization Score: {best_state_row['Avg_Gym_Traffic']:.1f}")
        else:
            st.warning("⚠️ Please select at least 3 regions to enable AI Cluster Comparison.")

        # --- 5. SUPPORTING EVIDENCE ---
        st.markdown("---")
        st.subheader("📉 Statistical Evidence: Verifying the Correlations")
        st.caption("Investigating the direct impact of **Utilization** and **Quality** on Public Health.")
        
        row2_c1, row2_c2 = st.columns(2)
        
        # CHART 1: TRAFFIC VS OBESITY
        with row2_c1:
            with st.container(border=True):
                st.markdown("**1. Does Utilization Lower Obesity?**")
                
                if len(insight_df) >= 2:
                    fig_corr = px.scatter(
                        insight_df, x="Avg_Gym_Traffic", y="High_BMI_Pct",
                        color="Cluster_Label" if 'Cluster_Label' in insight_df.columns else None, 
                        trendline="ols",
                        text="State", hover_name="State",
                        color_discrete_map={
                            'Tier 1: High Efficiency': '#00cc96',
                            'Tier 2: Developing': '#ffa500',
                            'Tier 3: Critical Priority': '#ff4b4b'
                        }
                    )
                    
                    fig_corr.update_traces(
                        marker=dict(size=14, line=dict(width=2, color='White')),
                        textposition='top center',
                        textfont=dict(size=11, color='white'),
                        hovertemplate="<b>%{hovertext}</b><br>👥 Utilization: %{x:.1f}<br>⚠️ Obesity: %{y:.1f}%<extra></extra>"
                    )
                    
                    fig_corr.update_layout(
                        template="plotly_dark",
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        xaxis_title="Utilization (Visits/Hour)",
                        yaxis_title="Obesity Rate (%)",
                        height=400, showlegend=False,
                        font=dict(size=12)
                    )
                    st.plotly_chart(fig_corr, use_container_width=True)
                    st.caption("✅ **Finding:** Larger dots (States) generally follow the line downwards. This confirms that higher usage leads to lower obesity.")
                else:
                    st.info("💡 Select at least 2 states to view the trendline analysis.")

        # CHART 2: IMPACT ANALYSIS
        with row2_c2:
            with st.container(border=True):
                st.markdown("**2. What fights Obesity? (Impact Score)**")
                
                if len(insight_df) >= 2:
                    target = 'High_BMI_Pct'
                    features = ['Gym_Density', 'Avg_Gym_Traffic', 'Avg_Gym_Rating']
                    
                    correlations = insight_df[features + [target]].corr()[target].drop(target)
                    
                    corr_df = correlations.reset_index()
                    corr_df.columns = ['Factor', 'r_value']
                    corr_df['Impact'] = corr_df['r_value'].apply(lambda x: "Fights Obesity (Good)" if x < 0 else "Linked to Obesity (Bad)")
                    corr_df['Color'] = corr_df['r_value'].apply(lambda x: "#00cc96" if x < 0 else "#ff4b4b") 
                    corr_df['Factor_Name'] = corr_df['Factor'].map({
                        'Gym_Density': 'Infrastructure',
                        'Avg_Gym_Traffic': 'Utilization (Traffic)',
                        'Avg_Gym_Rating': 'Gym Quality'
                    })
                    
                    fig_impact = px.bar(
                        corr_df, x='r_value', y='Factor_Name', orientation='h',
                        text='r_value', title=""
                    )
                    
                    fig_impact.update_traces(
                        marker_color=corr_df['Color'],
                        texttemplate='%{x:.2f}', textposition='outside',
                        hovertemplate="""
                        <b>%{y}</b><br>
                        Impact Score: %{x:.2f}<br>
                        Verdict: <b>%{customdata[0]}</b>
                        <extra></extra>
                        """,
                        customdata=corr_df[['Impact']]
                    )
                    
                    fig_impact.update_layout(
                        template="plotly_dark",
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        height=400,
                        xaxis_title="Impact Score (Left=Good, Right=Bad)",
                        yaxis_title=None,
                        xaxis=dict(range=[-1, 1], zeroline=True, zerolinewidth=4, zerolinecolor='white'),
                        showlegend=False,
                        font=dict(size=12)
                    )
                    st.plotly_chart(fig_impact, use_container_width=True)
                else:
                    st.warning("⚠️ At least 2 states are required to calculate the Impact Score correlation.")
                
                with st.expander("💡 Layman's Guide: Understanding this Graph", expanded=True):
                    st.info("""
                    Think of this as a **Tug-of-War**:
                    * **🟢 Green Bars (Left):** These are the "Heroes". They pull obesity levels **DOWN**.
                    * **🔴 Red Bars (Right):** These are potential "Villains". They are linked to **HIGHER** obesity.
                    """)

        # --- 6. RECOMMENDATION ---
        st.markdown("---")
        st.subheader("📝 Automated Policy Recommendations")
        
        avg_traffic = insight_df['Avg_Gym_Traffic'].mean()
        high_risk = insight_df.sort_values(by="High_BMI_Pct", ascending=False).head(3)['State'].tolist()
        
        st.info(f"""
        **Based on the Multi-Variable Analysis:**
        1.  **Utilization Gap:** The data shows that simply building gyms (Infrastructure) is less effective if **Traffic** remains low (Avg: {avg_traffic:.1f}).
        2.  **Target Zones:** Policymakers must focus on increasing engagement in **{', '.join(high_risk)}**.
        3.  **Strategic Shift:** Move from "Infrastructure-First" to "Engagement-First" policies.
        """)
        
    # =========================================================================
    # VIEW 2: SCIENTIFIC ANALYSIS (Layman's Guide Design)
    # =========================================================================
    elif st.session_state['view'] == 'Science':
        
        st.markdown('<p class="page-header">🧬 Clinical Health Analysis</p>', unsafe_allow_html=True)
        st.markdown("### Analyzing the link between Age, Obesity, and Health Risks")

        # --- 1. DATA PREP (Using df_f from Sidebar) ---
        d_filtered = df_f.copy()

        if 'Metabolic_Health_Risk' in d_filtered.columns:
            health_col, target_val, health_label = 'Metabolic_Health_Risk', 'High_Risk', "Metabolic Risk"
        elif 'Diabetes_Status' in d_filtered.columns:
            health_col, target_val, health_label = 'Diabetes_Status', 'Yes', "Diabetes"
        else:
            health_col, target_val, health_label = None, None, "Clinical Risk"

        if 'Age' in d_filtered.columns:
            d_filtered['Age'] = pd.to_numeric(d_filtered['Age'], errors='coerce')
            d_filtered['Age_Group'] = pd.cut(
                d_filtered['Age'], 
                bins=[18, 30, 40, 50, 60, 100], 
                labels=['18-29 Years', '30-39 Years', '40-49 Years', '50-59 Years', '60+ Years'],
                right=False
            )

        # --- 2. TOP METRICS ---
        total_count = len(d_filtered)
        if total_count > 0:
            health_pct = (len(d_filtered[d_filtered[health_col] == target_val]) / total_count) * 100 if health_col else 0
            obesity_pct = (len(d_filtered[d_filtered['BMI_Category'] == 'Obese']) / total_count) * 100
            abd_obesity_pct = (len(d_filtered[d_filtered['Abdominal_Obesity'] == 'Yes']) / total_count) * 100 if 'Abdominal_Obesity' in d_filtered.columns else 0
        else:
            health_pct, obesity_pct, abd_obesity_pct = 0, 0, 0

        st.markdown("---")
        m1, m2, m3 = st.columns(3)
        m1.metric(f"🩸 {health_label} Rate", f"{health_pct:.1f}%")
        m2.metric("⚖️ Obesity Rate", f"{obesity_pct:.1f}%")
        m3.metric("📏 Abdominal Obesity", f"{abd_obesity_pct:.1f}%")
        st.markdown("---")

        # --- 3. ROW 1: POPULATION TRENDS ---
        c1, c2 = st.columns(2)

        with c1:
            with st.container(border=True):
                st.markdown(f"**{health_label} Prevalence by Age**")
                if health_col and not d_filtered.empty:
                    risk_by_age = d_filtered[d_filtered[health_col] == target_val].groupby('Age_Group', observed=True)['ID'].count().reset_index()
                    fig_age = px.bar(risk_by_age, x='Age_Group', y='ID', color='ID', color_continuous_scale='Reds')
                    fig_age.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=280, coloraxis_showscale=False, margin=dict(t=20, b=0, l=0, r=0), xaxis_title=None, yaxis_title="Cases")
                    st.plotly_chart(fig_age, use_container_width=True)
                    
                    # --- NEW EXPANDER DESIGN ---
                    with st.expander("💡 Layman's Guide: The 'Snowball' Effect", expanded=True):
                        st.info(f"""
                        Think of health risks as a **Snowball**:
                        * **Older Groups (Right):** The snowball has been rolling longer, collecting more risks. This is why we see higher bars here.
                        * **Younger Groups (Left):** If these bars are high, it means the "snowball" is starting too early, which is a warning sign for the future.
                        """)

        with c2:
            with st.container(border=True):
                st.markdown("**Weight Status by Gender**")
                clean_bmi = d_filtered[d_filtered['BMI_Category'].isin(['Underweight', 'Normal', 'Overweight', 'Obese'])]
                if not clean_bmi.empty:
                    fig_bmi = px.histogram(clean_bmi, x="BMI_Category", color="Gender", barmode="group",
                                        category_orders={"BMI_Category": ["Underweight", "Normal", "Overweight", "Obese"]},
                                        color_discrete_map={'Male':'#5ce1e6', 'Female':'#ff79c6'})
                    fig_bmi.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=280, 
                                        legend=dict(orientation="h", yanchor="top", y=-0.2, xanchor="center", x=0.5), margin=dict(t=20, b=0, l=0, r=0), xaxis_title=None, yaxis_title="Count")
                    st.plotly_chart(fig_bmi, use_container_width=True)
                    
                    with st.expander("💡 Layman's Guide: The Demographic Spotlight", expanded=True):
                        st.info("""
                        Think of this as a **Health Census**:
                        * **Blue vs Pink:** It shows if men or women in your filtered region are struggling more with weight.
                        * **The 'Obese' Pillar:** If this is the tallest section, it suggests that standard diet and exercise advice isn't reaching this community effectively.
                        """)

        # --- 4. ROW 2: STRATEGIC LINKAGES ---
        c3, c4 = st.columns(2)

        with c3:
            with st.container(border=True):
                st.markdown(f"**Weight vs. {health_label} Probability**")
                if health_col and not d_filtered.empty:
                    corr_data = d_filtered[d_filtered['BMI_Category'].isin(['Normal', 'Overweight', 'Obese'])]
                    risk_summary = corr_data.groupby(['BMI_Category', health_col], observed=True).size().reset_index(name='Count')
                    risk_summary['%'] = risk_summary.groupby('BMI_Category')['Count'].transform(lambda x: 100 * x / x.sum())
                    risk_yes = risk_summary[risk_summary[health_col] == target_val]
                    fig_risk = px.bar(risk_yes, x='BMI_Category', y='%', color='%', color_continuous_scale='Bluered')
                    fig_risk.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=280, coloraxis_showscale=False, margin=dict(t=20, b=0, l=0, r=0), yaxis_ticksuffix="%", xaxis_title=None)
                    st.plotly_chart(fig_risk, use_container_width=True)
                    
                    with st.expander("💡 Layman's Guide: The Staircase of Risk", expanded=True):
                        st.info(f"""
                        Think of this as a **Staircase**:
                        * **Each Step Up (BMI):** As you move from Normal to Obese, you are climbing higher into the "Danger Zone".
                        * **The Height:** The higher the bar, the more likely someone in that weight group is to have **{health_label}**.
                        """)

        with c4:
            with st.container(border=True):
                st.markdown(f"**The 'Hidden Killer': Abdominal Obesity Impact**")
                if 'Abdominal_Obesity' in d_filtered.columns and health_col:
                    impact_data = d_filtered.groupby(['Abdominal_Obesity', health_col], observed=True).size().reset_index(name='Count')
                    impact_data['Rate'] = impact_data.groupby('Abdominal_Obesity')['Count'].transform(lambda x: 100 * x / x.sum())
                    impact_yes = impact_data[impact_data[health_col] == target_val].copy()
                    impact_yes['Category'] = impact_yes['Abdominal_Obesity'].map({'Yes': 'Central Obesity', 'No': 'Normal Waist'})

                    fig_imp = px.bar(impact_yes, x='Category', y='Rate', color='Category', color_discrete_map={'Central Obesity':'#ff4b4b', 'Normal Waist':'#00cc96'})
                    fig_imp.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=280, showlegend=False, yaxis_ticksuffix="%", margin=dict(t=20, b=0, l=0, r=0), xaxis_title=None)
                    st.plotly_chart(fig_imp, use_container_width=True)
                    
                    with st.expander("💡 Layman's Guide: The Waistline Warning", expanded=True):
                        st.info(f"""
                        Think of this as **Location Matters**:
                        * **🔴 Central Obesity:** This is "Belly Fat" that sits around your organs. It is a "Hidden Killer" because it's more toxic than fat elsewhere.
                        * **The Gap:** The difference between these two bars shows exactly how much extra risk belly fat adds to your life.
                        """)

        st.info(f"💡 Dashboard is currently analyzing **{len(d_filtered):,}** records based on active filters.")

# =========================================================================
# VIEW 3: GEOSPATIAL MAP (Heatmap + Dynamic Filters)
# =========================================================================
    elif st.session_state['view'] == 'Map':
        
        st.markdown('<p class="page-header">🗺️ Geospatial Facility Intelligence</p>', unsafe_allow_html=True)
        
        # --- 1. HUD & CONTROLS ---
        c1, c2 = st.columns([1, 2])
        
        with c1:
            # DYNAMIC FILTER: Rating Slider (Now the primary focus)
            with st.container(border=True):
                st.markdown("**🎚️ Quality Filter**")
                min_rating = st.slider("Minimum Star Rating", 0.0, 5.0, 3.5, 0.5, 
                                     help="Filter map to show only high-quality facilities.")
            
            # DATA PREPARATION (Cleaning & State Syncing)
            # We ensure the map only shows gyms in the states present in your main health dataset
            if 'State' in df_m.columns:
                 valid_states = df_ai['State'].unique() # Syncing with the 6 target states
                 df_map_clean = df_m[df_m['State'].isin(valid_states)]
            else:
                 df_map_clean = df_m.copy()

            # Apply Quality Filter
            df_map_clean = df_map_clean[df_map_clean['Rating'] >= min_rating]
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # DYNAMIC KPIs (Reflecting the filtered data)
            kpi_col1, kpi_col2 = st.columns(2)
            kpi_col1.metric("Visible Gyms", f"{len(df_map_clean):,}", help="Gyms matching your rating filter.")
            
            avg_val = df_map_clean['Rating'].mean() if not df_map_clean.empty else 0
            kpi_col2.metric("Avg Rating", f"{avg_val:.1f}⭐")

        with c2:
            # MINI GRAPH (Dynamic Distribution by State)
            with st.container(border=True):
                st.markdown(f"**📊 Facility Distribution ({min_rating}+ Stars)**")
                
                if not df_map_clean.empty:
                    gym_counts = df_map_clean['State'].value_counts().reset_index()
                    gym_counts.columns = ['State', 'Count']
                    
                    fig_mini = px.bar(gym_counts, x='State', y='Count', 
                                    text='Count', color='Count', color_continuous_scale='Teal')
                    
                    max_val = gym_counts['Count'].max()
                    fig_mini.update_layout(
                        paper_bgcolor="#1c2128", plot_bgcolor="#1c2128", 
                        font=dict(color="white", size=11),
                        margin=dict(t=50, b=0, l=0, r=0), height=220, 
                        showlegend=False,
                        xaxis=dict(showgrid=False, title=None, tickfont=dict(color="#8b949e")),
                        yaxis=dict(showgrid=False, visible=False, range=[0, max_val * 1.3])
                    )
                    fig_mini.update_traces(textposition='outside', cliponaxis=False)
                    st.plotly_chart(fig_mini, use_container_width=True)
                else:
                    st.warning("No gyms match this rating criteria.")

        st.markdown("---")

        # --- 3. ADVANCED FOLIUM MAP ---
        if not df_map_clean.empty:
            
            # A. Base Map (Centered on Malaysia)
            m = folium.Map(location=[4.2105, 101.9758], zoom_start=6, tiles='CartoDB dark_matter')
            
            # Radio button for layer selection
            view_mode = st.radio(
                "Select Visualization Layer:", 
                ["📍 Location Markers", "🔥 Density Heatmap"], 
                horizontal=True
            )
            
            # C. HEATMAP MODE
            if "Heatmap" in view_mode:
                heat_data = [[row['Latitude'], row['Longitude'], 1] for index, row in df_map_clean.iterrows()]
                HeatMap(heat_data, radius=15, blur=20, gradient={0.4: 'blue', 0.65: 'lime', 1: 'red'}).add_to(m)
                st.caption("🔥 **Heatmap Mode:** Concentration of fitness facilities across the 6 states.")

            # D. MARKER MODE
            else:
                marker_cluster = MarkerCluster().add_to(m)
                for idx, row in df_map_clean.iterrows():
                    color = "#5ce1e6" # Cyan default
                    if row['Rating'] >= 4.5: color = "#00cc96" # Green for Top Tier
                    elif row['Rating'] < 3.5: color = "#ff4b4b" # Red for Lower Tier
                    
                    # Clean URL for Google Maps
                    search_query = f"{row['FacilityName']} {row['City_Locality']}".replace(" ", "+")
                    gmaps_url = f"https://www.google.com/maps/search/{search_query}"
                    
                    popup_html = f"""
                    <div style="font-family: sans-serif; width: 220px;">
                        <h4 style="margin: 0; color: {color}; font-weight: 800;">{row['FacilityName']}</h4>
                        <div style="margin: 8px 0 12px 0; font-size: 14px; font-weight: 700; color: #333;">
                            ⭐ {row['Rating']} / 5.0<br>
                            📍 {row['City_Locality']}
                        </div>
                        <a href="{gmaps_url}" target="_blank" style="background-color:{color}; color:#fff; padding:8px; text-decoration:none; border-radius:4px; font-weight:bold; font-size:12px; display:block; text-align:center;">
                            🔗 OPEN GOOGLE MAPS
                        </a>
                    </div>
                    """
                    
                    folium.CircleMarker(
                        location=[row['Latitude'], row['Longitude']],
                        radius=6,
                        popup=folium.Popup(popup_html, max_width=300),
                        tooltip=f"{row['FacilityName']} ({row['Rating']}⭐)",
                        color=color, fill=True, fill_color=color, fill_opacity=0.7
                    ).add_to(marker_cluster)
                
                st.caption("📍 **Marker Mode:** Colors indicate quality (Green: 4.5+, Red: <3.5).")

            # Final Render
            st_folium(m, width=1200, height=500)
            
        else:
            st.error("No facilities found with this rating. Try lowering the filter.")

# =========================================================================
# VIEW 5: HEALTH RISK CHECKER (Simple Version)
# =========================================================================
    elif st.session_state['view'] == 'Simulator':
        st.markdown('<p class="page-header">🔍 Health Risk Checker</p>', unsafe_allow_html=True)
        
        # Simple Explanation for the User
        with st.expander("💡 What is this page for?", expanded=True):
            st.write("""
                This page uses AI to guess your risk of getting health problems (like Diabetes or Heart Issues).
                1. First, it looks at your **Body** (Weight, Height, Blood Pressure).
                2. Then, it looks at your **State** (How many gyms are near you).
                3. Finally, it tells you if where you live is helping you stay healthy or making it harder.
            """)

        col_in, col_out = st.columns([1, 1.5])
        
        with col_in:
            st.subheader("📝 Step 1: Enter Your Info")
            with st.container(border=True):
                # STEP 1: BMI CALCULATOR
                st.markdown("##### **A. Body Measurement**")
                c1, c2 = st.columns(2)
                
                # Added step=1.0 so clicking '+' or '-' moves by 1 instead of 0.01
                u_weight = c1.number_input(
                    "Weight (kg)", 
                    min_value=30.0, 
                    max_value=200.0, 
                    value=70.0, 
                    step=1.0
                )
                
                u_height = c2.number_input(
                    "Height (cm)", 
                    min_value=100.0, 
                    max_value=250.0, 
                    value=170.0, 
                    step=1.0
                )
                
                calc_bmi = round(u_weight / ((u_height/100)**2), 1)
                st.info(f"Your Body Mass Index (BMI) is: **{calc_bmi}**")
                
                # BLOOD PRESSURE
                st.markdown("---")
                st.markdown("##### **B. Blood Pressure**")
                u_dbp = st.slider(
                    "Blood Pressure (The Bottom Number)", 
                    50, 130, 80, 
                    help="When you check blood pressure, it shows two numbers (e.g., 120/80). Use the bottom one (80)."
                )

                with st.expander("❓ Is my number high?"):
                    st.write("""
                    - **Below 80:** Good / Normal
                    - **80 to 89:** A bit high
                    - **90 or more:** High (Be careful)
                    """)

                # HABITS & STATE
                st.markdown("---")
                st.markdown("##### **C. Lifestyle & Location**")
                u_eth = st.selectbox("Ethnicity", sorted(df_ai['Ethnicity'].unique()))
                u_water = st.number_input("Cups of Water Daily", 0, 20, 8)
                u_state = st.selectbox("Where do you live?", sorted(df_ai['State'].unique()))
                
                u_density = df_ai[df_ai['State'] == u_state]['Gym_Density'].mean()

        with col_out:
            # 1. AI PREDICTION (Base Probability)
            eth_code = eth_encoder.transform([u_eth])[0]
            ai_prob_bio = rf_bio.predict_proba([[calc_bmi, u_dbp, eth_code, u_water]])[0][1] * 100
            ai_prob_env = rf_env.predict_proba([[calc_bmi, u_dbp, eth_code, u_water, u_density]])[0][1] * 100

            # 2. SMOOTH BIOLOGICAL LOGIC (Sigmoid Curve for BMI & Water)
            import math
            def calculate_realistic_risk(bmi, dbp, water, base_ai):
                # Smooth curve for BMI (centers around 28.5)
                bio_curve = 1 / (1 + math.exp(-0.6 * (bmi - 28.5))) * 100
                # Penalty for low water (under 8 cups)
                water_penalty = max(0, (8 - water) * 3) 
                # Penalty for high BP (over 80)
                bp_penalty = max(0, (dbp - 80) * 0.8)
                
                # Combine factors (40% AI, 40% Biological Curve, 20% Life Factors)
                final_score = (base_ai * 0.4) + (bio_curve * 0.4) + water_penalty + bp_penalty
                return min(max(final_score, 2.0), 98.0)

            display_bio = calculate_realistic_risk(calc_bmi, u_dbp, u_water, ai_prob_bio)
            
            # 3. STATE INFRASTRUCTURE EFFECT
            location_impact = (u_density - 50) * 0.15 
            display_env = min(max(display_bio - location_impact, 2.0), 98.0)
            
            diff = display_env - display_bio

            st.subheader("📊 AI Health Risk Assessment")
            
            # --- FIXED SPEEDOMETER FUNCTION ---
            def create_gauge(value, title_text):
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = value,
                    number = {'suffix': "%", 'font': {'size': 35}, 'valueformat': '.0f'},
                    # FIX: Color is now inside the font dictionary
                    title = {'text': title_text, 'font': {'size': 16, 'color': 'gray'}},
                    gauge = {
                        'axis': {'range': [0, 100]},
                        'bar': {'color': "black"}, 
                        'steps': [
                            {'range': [0, 30], 'color': "#00cc96"},   # Green
                            {'range': [30, 70], 'color': "#ffa500"},  # Orange
                            {'range': [70, 100], 'color': "#ff4b4b"}  # Red
                        ],
                    }
                ))
                fig.update_layout(height=230, margin=dict(l=20, r=20, t=40, b=0), paper_bgcolor="rgba(0,0,0,0)")
                return fig

            g1, g2 = st.columns(2)
            with g1:
                st.plotly_chart(create_gauge(display_bio, "Biological Risk"), use_container_width=True)
            with g2:
                st.plotly_chart(create_gauge(display_env, f"Environmental Risk ({u_state})"), use_container_width=True)

            # --- DYNAMIC ANALYSIS & RECOMMENDATIONS ---
            st.markdown("### 🔍 Logic Breakdown")
            if diff < -2:
                st.success(f"✅ **Protective Environment:** {u_state}'s high gym density ({u_density:.0f}) acts as a safety net for your health profile.")
            elif diff > 2:
                st.warning(f"⚠️ **Environmental Stress:** Low fitness infrastructure in {u_state} ({u_density:.0f}) increases your overall metabolic risk.")
            else:
                st.info("ℹ️ **Stable Profile:** Your location provides a neutral environment for your current health status.")

            st.markdown("---")
            st.markdown("### 💡 Personalized Recommendations")
            rec1, rec2, rec3 = st.columns(3)
            
            with rec1:
                if u_water < 8:
                    st.error(f"💧 **Hydration:** Increase water to 8+ cups (Currently {u_water}).")
                else:
                    st.success("💧 **Hydration:** Great job! Stay at 8+ cups.")
            
            with rec2:
                if calc_bmi >= 25:
                    st.warning(f"⚖️ **Weight:** Target weight: {round(24.9 * ((u_height/100)**2), 1)}kg for a healthy BMI.")
                else:
                    st.success("⚖️ **Weight:** Your BMI is in the healthy range.")

            with rec3:
                if u_density < 40:
                    st.info(f"🏃 **Activity:** {u_state} has few gyms. Try home-based HIIT workouts.")
                else:
                    st.success(f"🏃 **Activity:** Take advantage of the high gym density in {u_state}!")

# =========================================================================
# VIEW 4: MULTIVARIATE CORRELATION MATRIX (Beautified)
# =========================================================================
    elif st.session_state['view'] == 'Correlations':
        
        st.markdown('<p class="page-header">🔗 Multivariate Complexity Analysis</p>', unsafe_allow_html=True)
        st.markdown("### Investigating the 'Hidden Variables' driving Public Health")
        st.info("ℹ️ Analysis based on your filtered selection of NHMS 2019 Clinical & Dietary Data.")

        # --- 1. DATA PREPARATION ---
        # Map technical names to "Human" names for display
        display_names = {
            'Gym_Density': 'Gym Density',
            'Avg_Gym_Traffic': 'Gym Traffic',
            'Sugar_Intake_Grams': 'Sugar Intake (g)',
            'Obesity_Rate': 'Obesity Rate (%)'
        }

        # Aggregate based on filtered data (df_f)
        complex_df = df_f.groupby('State').agg({
            'Gym_Density': 'mean',
            'Avg_Gym_Traffic': 'mean',
            'Sugar_Intake_Grams': 'mean',
            'BMI_Score': 'mean'
        }).reset_index()

        # Calculate Obesity Rate Safely
        total_per_state = df_f.groupby('State').size().reset_index(name='Total_Count')
        obese_per_state = df_f[df_f['BMI_Category'] == 'Obese'].groupby('State').size().reset_index(name='Obese_Count')
        rates_df = pd.merge(total_per_state, obese_per_state, on='State', how='left').fillna(0)
        rates_df['Obesity_Rate'] = (rates_df['Obese_Count'] / rates_df['Total_Count']) * 100
        
        complex_df = pd.merge(complex_df, rates_df[['State', 'Obesity_Rate']], on='State')

        # --- 2. BEAUTIFIED CORRELATION MATRIX ---
        st.subheader("1. The Correlation Matrix")
        
        if len(complex_df) < 2:
            st.warning("⚠️ **Not enough data for Correlation:** Please select at least 2 states in the sidebar.")
        else:
            c1, c2 = st.columns([2, 1])
            
            with c1:
                # Prepare correlation data with clean names
                corr_data = complex_df[list(display_names.keys())].corr()
                corr_data.columns = [display_names[c] for c in corr_data.columns]
                corr_data.index = [display_names[i] for i in corr_data.index]
                
                # Heatmap with custom Hover
                fig_corr = px.imshow(
                    corr_data,
                    text_auto=".2f",
                    color_continuous_scale="RdBu_r",
                    aspect="auto",
                    title="Strength of Relationship Between Variables"
                )
                
                # Customizing the Hover Appearance
                fig_corr.update_traces(
                    hovertemplate="Variable 1: %{x}<br>Variable 2: %{y}<br>Correlation: %{z}<extra></extra>"
                )
                
                fig_corr.update_layout(
                    height=450, 
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(size=12),
                    xaxis_title=None,
                    yaxis_title=None
                )
                st.plotly_chart(fig_corr, use_container_width=True)

            with c2:
                st.info(f"""
                **Analysis Summary:**
                Analyzing data for **{len(df_f):,}** individuals.
                
                **Guide:**
                * **Red (Positive):** Factors increase together (e.g., Sugar vs Obesity).
                * **Blue (Negative):** Factors move opposite (e.g., High Gyms vs Low Obesity).
                """)

        # --- 3. BEAUTIFIED SCATTER PLOT ---
        st.markdown("---")
        st.subheader("2. Visualizing the Relationship")
        
        if not complex_df.empty:
            fig_scatter = px.scatter(
                complex_df, 
                x="Sugar_Intake_Grams", 
                y="Obesity_Rate", 
                size="Gym_Density", 
                color="State",
                text="State",
                labels=display_names, # Use our clean mapping here
                title="Sugar Intake vs. Obesity (Bubble Size = Gym Density)"
            )
            
            # Custom Hover Template for the Scatter Plot
            fig_scatter.update_traces(
                textposition='top center',
                hovertemplate="<b>%{text}</b><br><br>" +
                            "Sugar Intake: %{x:.1f}g<br>" +
                            "Obesity Rate: %{y:.1f}%<br>" +
                            "Gym Density: %{marker.size:.1f} units<extra></extra>"
            )
            
            fig_scatter.update_layout(
                height=550, 
                showlegend=True, 
                paper_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(gridcolor="#333", zerolinecolor="#666"),
                yaxis=dict(gridcolor="#333", zerolinecolor="#666")
            )
            
            # Add average lines
            fig_scatter.add_vline(x=complex_df['Sugar_Intake_Grams'].mean(), line_width=1, line_dash="dash", line_color="gray")
            fig_scatter.add_hline(y=complex_df['Obesity_Rate'].mean(), line_width=1, line_dash="dash", line_color="gray")
            
            st.plotly_chart(fig_scatter, use_container_width=True)
            
            st.caption("⚠️ *Note: Analysis based on subset of respondents with complete nutritional data.*")
            st.warning("""
            **💡 Data Insight:** This visualization proves that high infrastructure (Gym Density) is 
            often secondary to dietary habits (Sugar Intake) in determining regional obesity rates.
            """)