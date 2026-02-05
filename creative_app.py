import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Bolt | Ads Creative Analyst", 
    page_icon="⚡",
    layout="wide"
)

# --- BRANDING CONSTANTS ---
BOLT_GREEN = "#2A9C64"
BOLT_DARK_GREEN = "#0C2C1C"
BOLT_BLACK = "#000000"
BOLT_WHITE = "#FFFFFF"
BOLT_LIGHT_BG = "#E5F4EA" # Very light green for backgrounds
GREY_ACCENT = "#F3F4F6"

# --- CUSTOM BRANDING CSS (Bolt Theme) ---
st.markdown(f"""
    <style>
        /* IMPORT INTER FONT */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;800&display=swap');

        /* 1. Main Layout & Global Fonts */
        html, body, [class*="css"] {{
            font-family: 'Inter', sans-serif;
            background-color: {BOLT_WHITE};
            color: {BOLT_DARK_GREEN};
        }}
        
        .stApp {{
            background-color: {BOLT_WHITE};
        }}
        
        /* 2. Headings (Inter Display styling) */
        h1, h2, h3 {{ 
            color: {BOLT_BLACK} !important; 
            font-weight: 600; 
            letter-spacing: -0.5px;
        }}
        
        h1 {{ font-weight: 800; }}

        /* 3. Metric Cards */
        div[data-testid="stMetric"] {{
            background-color: {BOLT_WHITE};
            padding: 20px;
            border-radius: 0px; /* Bolt often uses sharp or tight corners, keeping it clean */
            border: 1px solid #E5E7EB;
            border-left: 6px solid {BOLT_GREEN};
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        }}
        
        div[data-testid="stMetricLabel"] {{
            font-weight: 600;
            color: {BOLT_DARK_GREEN};
        }}

        div[data-testid="stMetricValue"] {{
            font-family: 'Inter', sans-serif;
            font-weight: 800;
            color: {BOLT_GREEN};
        }}
        
        /* 4. Insight Boxes */
        .insight-box {{
            background-color: {BOLT_LIGHT_BG}; 
            border: 1px solid {BOLT_GREEN};
            padding: 20px;
            margin-top: 15px;
            margin-bottom: 25px;
            border-radius: 8px;
            font-size: 1.05em;
            color: {BOLT_DARK_GREEN};
            font-weight: 500;
        }}
        
        .warning-box {{
            background-color: #FEF2F2; 
            border: 1px solid #EF4444;
            padding: 20px;
            margin-top: 15px;
            margin-bottom: 25px;
            border-radius: 8px;
            color: #991B1B;
            font-weight: 500;
        }}

        /* 5. Summary Box */
        .summary-box {{
            padding: 25px;
            border-radius: 12px;
            margin-bottom: 20px;
            border: 2px solid {BOLT_DARK_GREEN};
            background-color: {BOLT_WHITE};
            box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.05);
        }}

        .summary-box h3 {{
            color: {BOLT_GREEN} !important;
            font-weight: 800;
        }}
        
        /* 6. Buttons / File Uploader */
        .stFileUploader > div > button {{
            background-color: {BOLT_GREEN};
            color: white;
            border: none;
        }}
        
        /* 7. Footer / Methodology */
        .methodology-box {{
            background-color: {BOLT_DARK_GREEN};
            padding: 25px;
            border-radius: 12px;
            font-size: 0.9em;
            color: {BOLT_WHITE}; /* White text on dark green bg */
            margin-top: 50px;
        }}
        
        .methodology-box h4 {{
            color: {BOLT_GREEN} !important;
        }}
        
        hr {{
            border-color: {BOLT_GREEN};
            opacity: 0.2;
        }}
    </style>
""", unsafe_allow_html=True)

# --- GLOBAL TOOLTIPS ---
tooltips = {
    'launch_gap': "The average number of days between two creative launches.",
    'drought': "The longest single period of time where NO new ads were launched.",
    'freshness': "Fresh (<21 Days) vs. Fatigued (>21 Days).",
    'cpa': "Cost Per Acquisition (Cost / Conversions).",
    'ctr': "Click Through Rate (Clicks / Impressions).",
    'roas': "Return on Ad Spend (Conversion Value / Cost)."
}

st.title("⚡ Google Ads Creative Analyst")
st.markdown("Automated strategic analysis to understand **Velocity**, **Fatigue**, and **Creative Efficiency**.")

# --- DATA LOADING & ROBUST PREPROCESSING ---
@st.cache_data
def load_data(file):
    # STEP 1: Smart Header Detection (Skip junk rows)
    try:
        file.seek(0)
        content = file.read().decode('utf-8').splitlines()
        header_row_index = 0
        for i, line in enumerate(content):
            if 'Campaign' in line and 'Cost' in line:
                header_row_index = i
                break
        file.seek(0)
        df = pd.read_csv(file, skiprows=header_row_index)
    except Exception:
        file.seek(0)
        df = pd.read_csv(file)

    # STEP 2: Cleaning
    df.columns = df.columns.str.strip()
    
    # Drop "Total" row if exists
    if 'Campaign' in df.columns:
        df = df[df['Campaign'] != 'Total']
    
    # Convert Dates
    if 'Day' in df.columns:
        df['Day'] = pd.to_datetime(df['Day'])
    
    # Numeric Conversions
    cols_to_clean = ['Cost', 'Impr.', 'Clicks', 'Conversions', 'Ctr', 'Cost / conv.', 'Conv. value']
    for col in cols_to_clean:
        if col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].astype(str).str.replace(',', '').str.replace('%', '')
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    # STEP 3: FORCE CALCULATE DERIVED METRICS
    if 'Clicks' in df.columns and 'Impr.' in df.columns:
        df['Ctr'] = (df['Clicks'] / df['Impr.'].replace(0, 1)) * 100
    
    if 'Cost' in df.columns and 'Conversions' in df.columns:
        df['Cost / conv.'] = df['Cost'] / df['Conversions'].replace(0, 1)
        df['Cost / conv.'] = df['Cost / conv.'].replace([np.inf, -np.inf], 0)

    if 'Cost' in df.columns and 'Conv. value' in df.columns:
        df['ROAS'] = df['Conv. value'] / df['Cost'].replace(0, 1)
    else:
        df['ROAS'] = 0

    # STEP 4: INFER LAUNCH DATES
    if 'Ad ID' in df.columns and 'Day' in df.columns:
        # Find earliest date for each Ad ID
        launch_dates = df.groupby('Ad ID')['Day'].min().reset_index()
        launch_dates.rename(columns={'Day': 'launch_date'}, inplace=True)
        
        df = df.merge(launch_dates, on='Ad ID', how='left')
        df['ad_age_days'] = (df['Day'] - df['launch_date']).dt.days
        
        # Categorize Age
        df['Freshness'] = df['ad_age_days'].apply(lambda x: 'Fresh (<21d)' if x < 21 else 'Fatigued (>21d)')
        
        # Weekly Grouping for Velocity
        df['week_start'] = df['Day'].dt.to_period('W-MON').apply(lambda r: r.start_time)

    return df

# --- MAIN APP LOGIC ---
uploaded_file = st.file_uploader("Upload Google Ads CSV", type=['csv'])

if uploaded_file is not None:
    # Load
    try:
        df = load_data(uploaded_file)
        st.success("✅ Data Processed Successfully")
        
        # Validation
        required = ['Ad ID', 'Day', 'Cost', 'Conversions']
        if not all(col in df.columns for col in required):
            st.error(f"Missing columns: {set(required) - set(df.columns)}")
            st.stop()

    except Exception as e:
        st.error(f"Error: {e}")
        st.stop()

    # --- SIDEBAR FILTERS ---
    st.sidebar.header("⚙️ Settings")
    if 'Campaign' in df.columns:
        camps = st.sidebar.multiselect("Filter Campaign", df['Campaign'].unique(), default=df['Campaign'].unique())
        df = df[df['Campaign'].isin(camps)]

    min_spend = st.sidebar.number_input("Min Spend to analyze Ad (€)", value=10)
    
    st.divider()

    # =========================================================
    # SECTION 1: RHYTHM & VELOCITY
    # =========================================================
    st.header("1. Creative Pulse (Rhythm)")
    st.caption("Are you launching consistently? Consistency is the #1 driver of account growth.")

    # 1. Calculate Launch Gaps
    unique_launches = sorted(df['launch_date'].unique())
    
    if len(unique_launches) > 1:
        date_diffs = pd.Series(unique_launches).diff().dt.days.dropna()
        avg_gap = date_diffs.mean()
        max_gap = date_diffs.max()
    else:
        avg_gap = 0
        max_gap = 0

    col1, col2, col3 = st.columns(3)
    col1.metric("Unique Launch Days", len(unique_launches))
    col2.metric("Avg Days Between Launches", f"{avg_gap:.1f} days", help=tooltips['launch_gap'])
    col3.metric("Longest Drought", f"{max_gap:.0f} days", help=tooltips['drought'])

    # Analyst Note
    txt_rhythm = f"💡 **Analyst Note:** Your average launch gap is **{avg_gap:.1f} days**."
    if avg_gap <= 7:
        txt_rhythm += " 🏆 **Elite Consistency:** You are launching weekly. This keeps creative fatigue away."
    elif avg_gap <= 14:
        txt_rhythm += " ✅ **Good Rhythm:** Launching every two weeks is sustainable."
    else:
        txt_rhythm += " ⚠️ **Inconsistent:** Irregular testing makes performance unpredictable. Aim for <14 days."
    
    if max_gap > 30:
         txt_rhythm += f"<br><br>🚨 **Risk Alert:** You went **{max_gap} days** without a single launch. Accounts often crash after long pauses."

    st.markdown(f'<div class="insight-box">{txt_rhythm}</div>', unsafe_allow_html=True)

    st.divider()

    # =========================================================
    # SECTION 2: PORTFOLIO COMPOSITION
    # =========================================================
    st.header("2. Spend Composition: Fresh vs. Fatigued")
    st.caption("How much of your budget goes to testing new ideas (<21 Days) vs. running old winners?")

    # Group spend by week and freshness
    comp_df = df.groupby(['week_start', 'Freshness'])['Cost'].sum().reset_index()
    
    # Calculate Fresh Share
    total_spend = df['Cost'].sum()
    fresh_spend = df[df['Freshness'] == 'Fresh (<21d)']['Cost'].sum()
    fresh_share = (fresh_spend / total_spend) * 100 if total_spend > 0 else 0

    # Visualization
    fig_comp = px.bar(comp_df, x='week_start', y='Cost', color='Freshness', 
                      title="Weekly Spend by Creative Age",
                      # BOLT COLOR MAPPING
                      color_discrete_map={'Fresh (<21d)': BOLT_GREEN, 'Fatigued (>21d)': BOLT_DARK_GREEN})
    
    # Update Chart Fonts for Branding
    fig_comp.update_layout(font_family="Inter", title_font_family="Inter", title_font_weight=600)
    st.plotly_chart(fig_comp, use_container_width=True)

    # Analyst Note
    txt_comp = f"💡 **Analyst Note:** **{fresh_share:.1f}%** of your total spend is on Fresh ads."
    if fresh_share > 50:
        txt_comp += " **High Volatility:** You are spending mostly on unproven ads. Expect CPA swings."
    elif fresh_share < 15:
        txt_comp += " **Stagnation Risk:** You are relying heavily on old ads. If they die, your account crashes."
    else:
        txt_comp += " **Healthy Balance:** You are mixing stability (old ads) with testing (new ads)."
    
    st.markdown(f'<div class="insight-box">{txt_comp}</div>', unsafe_allow_html=True)

    st.divider()

    # =========================================================
    # SECTION 3: OLD VS NEW
    # =========================================================
    st.header("3. Performance: Old vs. New")
    st.caption("Comparing aggregate performance. Do new ads beat the old winners?")

    # Group Data
    perf_comp = df.groupby('Freshness').agg({
        'Cost': 'sum',
        'Conversions': 'sum',
        'Impr.': 'sum',
        'Clicks': 'sum'
    }).reset_index()

    # Calculate Metrics
    perf_comp['CPA'] = perf_comp['Cost'] / perf_comp['Conversions'].replace(0, 1)
    perf_comp['CTR'] = (perf_comp['Clicks'] / perf_comp['Impr.'].replace(0, 1)) * 100
    
    # Display Table with Deltas
    fresh_row = perf_comp[perf_comp['Freshness'] == 'Fresh (<21d)'].iloc[0] if not perf_comp[perf_comp['Freshness'] == 'Fresh (<21d)'].empty else None
    old_row = perf_comp[perf_comp['Freshness'] == 'Fatigued (>21d)'].iloc[0] if not perf_comp[perf_comp['Freshness'] == 'Fatigued (>21d)'].empty else None

    if fresh_row is not None and old_row is not None:
        c1, c2, c3 = st.columns(3)
        
        # CPA Logic
        cpa_delta = ((fresh_row['CPA'] - old_row['CPA']) / old_row['CPA']) * 100
        c1.metric("Fresh CPA", f"${fresh_row['CPA']:.2f}", f"{cpa_delta:+.1f}% vs Old", delta_color="inverse")
        
        # CTR Logic
        ctr_delta = ((fresh_row['CTR'] - old_row['CTR']) / old_row['CTR']) * 100
        c2.metric("Fresh CTR", f"{fresh_row['CTR']:.2f}%", f"{ctr_delta:+.1f}% vs Old")
        
        # Spend Share
        c3.metric("Fresh Spend", f"${fresh_row['Cost']:.0f}")

        # Insight with Simpson's Paradox Logic
        if cpa_delta < 0:
            st.markdown('<div class="insight-box">✅ **Great Testing:** Your NEW ads are cheaper (CPA) than your old ads. You have found winners. Scale them!</div>', unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="insight-box">
            ℹ️ **Why is Fresh CPA higher? (The Survivor Bias)**<br>
            It is normal for "Fresh" ads to have a higher CPA than "Fatigued" ads.
            <br>
            <b>Why?</b> "Fatigued" ads are simply the winners that survived. "Fresh" ads include both future winners AND failures that you haven't turned off yet.
            <br>
            <b>Action:</b> Don't panic. Just cut the losers in the Fresh bucket quickly.
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("Not enough data in both buckets to compare.")

    st.divider()

    # =========================================================
    # SECTION 4: THE DECAY CURVE
    # =========================================================
    st.header("4. The Decay Curve")
    st.caption("How performance changes day-by-day after launch. Use this to find your 'Creative Half-Life'.")

    metric_choice = st.selectbox("Select Metric for Decay:", ['Cost / conv.', 'Ctr', 'ROAS'], index=0)

    # Group by Age Day
    decay_df = df.groupby('ad_age_days').agg({
        'Cost': 'sum', 
        'Conversions': 'sum', 
        'Clicks': 'sum', 
        'Impr.': 'sum',
        'Conv. value': 'sum' if 'Conv. value' in df.columns else 'count'
    }).reset_index()

    # Limit to first 60 days
    decay_df = decay_df[decay_df['ad_age_days'] <= 60]

    # Calc Metric
    if metric_choice == 'Cost / conv.':
        decay_df['y'] = decay_df['Cost'] / decay_df['Conversions'].replace(0, 1)
        # Filter noise
        decay_df = decay_df[decay_df['Conversions'] > 0]
        title = "CPA ($) by Days Since Launch"
    elif metric_choice == 'Ctr':
        decay_df['y'] = (decay_df['Clicks'] / decay_df['Impr.']) * 100
        title = "CTR (%) by Days Since Launch"
    else: # ROAS
        decay_df['y'] = decay_df['Conv. value'] / decay_df['Cost'].replace(0, 1)
        title = "ROAS by Days Since Launch"

    # Smooth Line
    decay_df['y_smooth'] = decay_df['y'].rolling(window=7, min_periods=1).mean()

    # Plot
    fig_decay = px.line(decay_df, x='ad_age_days', y='y_smooth', title=title, markers=True)
    
    # BOLT BRANDING: DARK GREEN LINE
    fig_decay.update_traces(line_color=BOLT_DARK_GREEN, line_width=3, marker_color=BOLT_GREEN)
    fig_decay.update_layout(font_family="Inter", title_font_family="Inter")
    
    # Add Trendline logic
    if len(decay_df) > 14:
        start_val = decay_df['y_smooth'].iloc[0]
        end_val = decay_df['y_smooth'].iloc[-1]
        
        # Annotation for Day 14
        fig_decay.add_vline(x=14, line_dash="dash", line_color=BOLT_GREEN, annotation_text="Day 14")
        
        st.plotly_chart(fig_decay, use_container_width=True)

        # Decay Insight
        decay_pct = ((end_val - start_val) / start_val) * 100
        
        is_bad = (decay_pct > 0) if metric_choice == 'Cost / conv.' else (decay_pct < 0)
        
        txt_decay = f"💡 **Analyst Note:** From start to end (Day 60), your {metric_choice}"
        if is_bad:
            txt_decay += f" **worsened by {abs(decay_pct):.1f}%**."
            st.markdown(f'<div class="warning-box">{txt_decay} Fatigue is real. Refresh creatives monthly.</div>', unsafe_allow_html=True)
        else:
            txt_decay += f" **improved by {abs(decay_pct):.1f}%**."
            st.markdown(f'<div class="insight-box">{txt_decay} Your ads are "Evergreen" - they get better with time (algorithm learning).</div>', unsafe_allow_html=True)
    else:
        st.info("Not enough data history to plot decay.")

    st.divider()

    # =========================================================
    # SECTION 5: GOOGLE SPECIFIC - FORMAT BATTLE
    # =========================================================
    st.header("5. Format Battle (Google Specific)")
    st.caption("Which format gives the best ROI? Video, Image, or Text?")

    if 'Ad type' in df.columns:
        format_df = df.groupby('Ad type').agg({
            'Cost': 'sum', 
            'Conversions': 'sum', 
            'Clicks': 'sum', 
            'Impr.': 'sum'
        }).reset_index()

        format_df['CPA'] = format_df['Cost'] / format_df['Conversions'].replace(0, 1)
        format_df['CTR'] = (format_df['Clicks'] / format_df['Impr.']) * 100
        
        # Remove low data rows
        format_df = format_df[format_df['Cost'] > min_spend]
        
        # Define color sequence for multibar charts
        bolt_palette = [BOLT_GREEN, BOLT_DARK_GREEN, "#5CD694", "#1E4F38", BOLT_BLACK]

        col1, col2 = st.columns(2)
        with col1:
             fig_fmt_cpa = px.bar(format_df, x='Ad type', y='CPA', color='Ad type', 
                                  title="Cost Per Acquisition (Lower is Better)",
                                  color_discrete_sequence=bolt_palette)
             fig_fmt_cpa.update_layout(font_family="Inter", title_font_family="Inter")
             st.plotly_chart(fig_fmt_cpa, use_container_width=True)
        with col2:
             fig_fmt_ctr = px.bar(format_df, x='Ad type', y='CTR', color='Ad type', 
                                  title="CTR (Higher is Better)",
                                  color_discrete_sequence=bolt_palette)
             fig_fmt_ctr.update_layout(font_family="Inter", title_font_family="Inter")
             st.plotly_chart(fig_fmt_ctr, use_container_width=True)
             
        # Format Insight
        best_format = format_df.sort_values('CPA').iloc[0]
        st.markdown(f"""
        <div class="insight-box">
        🏆 **Winner:** <b>{best_format['Ad type']}</b> is your most efficient format with a CPA of <b>${best_format['CPA']:.2f}</b>.
        <br>Strategy: Shift budget from high-CPA formats into {best_format['Ad type']}.
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    # =========================================================
    # SECTION 6: EXECUTIVE REPORT CARD
    # =========================================================
    st.header("6. Executive Summary")
    
    score = 0
    strengths = []
    weaknesses = []

    # 1. Check Rhythm
    if avg_gap <= 10:
        score += 1
        strengths.append(f"**High Velocity:** Launching every {avg_gap:.1f} days.")
    else:
        weaknesses.append(f"**Low Velocity:** Too slow ({avg_gap:.1f} days). Aim for <10.")

    # 2. Check Freshness
    if 20 <= fresh_share <= 50:
        score += 1
        strengths.append("**Balanced Portfolio:** Healthy mix of testing vs. scaling.")
    elif fresh_share < 10:
        weaknesses.append("**Stale Account:** <10% spend on new ads.")

    # 3. Check Trend
    # Determine global CPA trend
    if len(df) > 0:
        global_cpa = df.groupby('week_start')['Cost'].sum() / df.groupby('week_start')['Conversions'].sum()
        if len(global_cpa) > 1:
            trend = global_cpa.iloc[-1] - global_cpa.iloc[0]
            if trend < 0:
                score += 1
                strengths.append("**Costs Decreasing:** CPA is trending down over time.")
            else:
                weaknesses.append("**Costs Rising:** CPA is trending up.")

    verdict = "💎 Elite" if score == 3 else "🚀 Strong" if score == 2 else "🚨 Needs Work"
    
    st.markdown(f"""
    <div class="summary-box">
        <h3>Verdict: {verdict} ({score}/3)</h3>
        <p><strong>✅ Strengths:</strong></p>
        <ul>{''.join([f'<li>{s}</li>' for s in strengths])}</ul>
        <p><strong>⚠️ Action Items:</strong></p>
        <ul>{''.join([f'<li>{w}</li>' for w in weaknesses])}</ul>
    </div>
    """, unsafe_allow_html=True)

    # =========================================================
    # SECTION 7: METHODOLOGY & FAQ
    # =========================================================
    st.header("7. Methodology & FAQ")
    st.caption("How we calculated these numbers.")

    st.markdown("""
    <div class="methodology-box">
        <h4>📚 Data Processing Logic</h4>
        <p><b>1. Launch Date Inference:</b><br>
        Google Ads Reports do not natively export a "Launch Date" column. We calculate this by looking at your data and finding the <b>very first date</b> a specific Ad ID recorded an impression. This allows us to determine the "Age" of every ad.</p>
        
        <p><b>2. Fresh vs. Fatigued:</b><br>
        We classify any ad launched within the last <b>21 days</b> as "Fresh". Anything older is "Fatigued" (or "Mature"). 
        <i>Why 21 days?</i> In most accounts, 3 weeks is the standard learning phase. After that, an ad is usually stable.</p>

        <p><b>3. Velocity & Launch Gaps:</b><br>
        We look at the unique dates where new ads appeared. The "Avg Launch Gap" is the average number of days between these dates. 
        <i>Example:</i> If you launch on Monday and then next Monday, your gap is 7 days.</p>

        <p><b>4. The Decay Curve:</b><br>
        We align all ads to "Day 0" (their specific launch day) and average their performance. This removes seasonality (e.g., Black Friday) and shows the <b>true</b> performance degradation of your creative concepts over time.</p>
    </div>
    """, unsafe_allow_html=True)

else:
    st.info("👋 Upload your Google Ads CSV to generate the report.")
