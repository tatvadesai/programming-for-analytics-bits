import streamlit as st
import pandas as pd
import numpy as np
import datetime as dt
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# -----------------------------------------------------------------------------
# 1. CONFIG & SETUP
# -----------------------------------------------------------------------------
st.set_page_config(page_title="Customer Segmentation Dashboard", layout="wide")

# Constants
RANDOM_STATE = 42
K_CLUSTERS = 4
SEGMENT_COLOR_MAP = {
    "Champions": "#2ECC71",         # Green
    "Potential Loyalists": "#3498DB", # Blue
    "At Risk": "#E67E22",           # Orange
    "Lost": "#E74C3C",              # Red
    "Other": "#95A5A6"
}

# -----------------------------------------------------------------------------
# 2. DATA LOADING & PROCESSING FUNCTIONS
# -----------------------------------------------------------------------------

@st.cache_data
def load_data(file_path='data.csv'):
    """Loads and cleans data following the notebook's logic."""
    try:
        df = pd.read_csv(file_path, encoding='unicode_escape')
    except FileNotFoundError:
        st.error(f"File {file_path} not found. Please ensure it is in the same directory.")
        return pd.DataFrame()

    df['ORDERDATE'] = pd.to_datetime(df['ORDERDATE'])
    
    numeric_cols = ['SALES', 'QUANTITYORDERED', 'PRICEEACH', 'MSRP']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    essential_cols = ['ORDERDATE', 'ORDERNUMBER', 'CUSTOMERNAME', 'SALES']
    df.dropna(subset=essential_cols, inplace=True)
    df = df[~df.duplicated()].copy()
    df = df[df['SALES'] > 0]
    df = df[df['QUANTITYORDERED'] > 0]
    df.sort_values('ORDERDATE', inplace=True)
    df.reset_index(drop=True, inplace=True)
    
    return df

@st.cache_data
def compute_rfm(df, reference_date=None):
    """Computes RFM metrics from the transaction dataframe."""
    if df.empty:
        return pd.DataFrame()

    if reference_date is None:
        reference_date = df['ORDERDATE'].max() + dt.timedelta(days=1)

    rfm = df.groupby('CUSTOMERNAME').agg({
        'ORDERDATE': lambda x: (reference_date - x.max()).days,
        'ORDERNUMBER': 'count',
        'SALES': 'sum'
    })

    rfm.rename(columns={
        'ORDERDATE': 'Recency',
        'ORDERNUMBER': 'Frequency',
        'SALES': 'Monetary'
    }, inplace=True)

    rfm = rfm[rfm['Recency'] > 0]
    return rfm

@st.cache_data
def get_rfm_scaled(rfm_df):
    """Helper to just get scaled data for Elbow method or Clustering."""
    if rfm_df.empty:
        return None
    rfm_log = rfm_df[['Recency', 'Frequency', 'Monetary']].apply(np.log, axis=1)
    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm_log)
    return rfm_scaled

@st.cache_data
def compute_elbow_data(rfm_df, max_k=10):
    """Calculates inertia for k=1 to max_k for the Elbow Plot."""
    if rfm_df.empty or len(rfm_df) < max_k:
        return []
    
    rfm_scaled = get_rfm_scaled(rfm_df)
    if rfm_scaled is None: # Handle case where rfm_df is empty
        return []
    inertia = []
    for k in range(1, max_k + 1):
        # Ensure that the number of clusters is not greater than the number of samples
        if k > len(rfm_df):
            break
        kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        kmeans.fit(rfm_scaled)
        inertia.append(kmeans.inertia_)
    return inertia

@st.cache_data
def perform_clustering(rfm_df, k=4):
    """Applies Log Transform, Scaling, and KMeans clustering."""
    if rfm_df.empty or len(rfm_df) < k:
        return rfm_df

    rfm_scaled = get_rfm_scaled(rfm_df)
    rfm_scaled_df = pd.DataFrame(rfm_scaled, index=rfm_df.index, columns=['R_scaled', 'F_scaled', 'M_scaled'])

    kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    clusters = kmeans.fit_predict(rfm_scaled)
    
    rfm_final = rfm_df.copy()
    rfm_final['Cluster'] = clusters
    rfm_final = rfm_final.join(rfm_scaled_df)

    # --- Dynamic Segment Naming ---
    # Normalize means to score "goodness"
    cluster_stats = rfm_final.groupby('Cluster')[['Recency', 'Frequency', 'Monetary']].mean()
    pop_means = rfm_final[['Recency', 'Frequency', 'Monetary']].mean()
    relative_stats = cluster_stats / pop_means

    # Score = F + M - R (Higher is better)
    scores = (relative_stats['Frequency'] + relative_stats['Monetary']) - relative_stats['Recency']
    sorted_clusters = scores.sort_values(ascending=False).index.tolist()
    
    mapping = {}
    # 1. Best Score -> Champions
    mapping[sorted_clusters[0]] = "Champions"
    # 2. Worst Score -> Lost
    mapping[sorted_clusters[-1]] = "Lost"
    
    # 3. Middle clusters
    mid_clusters = sorted_clusters[1:-1]
    if len(mid_clusters) == 2:
        c1, c2 = mid_clusters
        # Compare Recency: Higher Recency = At Risk
        if cluster_stats.loc[c1, 'Recency'] > cluster_stats.loc[c2, 'Recency']:
            mapping[c1] = "At Risk"
            mapping[c2] = "Potential Loyalists"
        else:
            mapping[c1] = "Potential Loyalists"
            mapping[c2] = "At Risk"
    else:
        for c in mid_clusters:
            mapping[c] = "Other"

    rfm_final['Segment'] = rfm_final['Cluster'].map(mapping)
    return rfm_final

# -----------------------------------------------------------------------------
# 3. SIDEBAR FILTERS
# -----------------------------------------------------------------------------
def render_sidebar(df):
    st.sidebar.header("Filters")
    min_date, max_date = df['ORDERDATE'].min(), df['ORDERDATE'].max()
    
    start_date = st.sidebar.date_input("Start Date", min_date, min_value=min_date, max_value=max_date)
    end_date = st.sidebar.date_input("End Date", max_date, min_value=min_date, max_value=max_date)
    
    if start_date > end_date:
        st.sidebar.error("Start date must be before end date.")
        start_date, end_date = min_date, max_date

    all_products = sorted(df['PRODUCTLINE'].unique())
    selected_products = st.sidebar.multiselect("Product Line", all_products, default=all_products)

    all_countries = sorted(df['COUNTRY'].unique())
    selected_countries = st.sidebar.multiselect("Country", all_countries, default=all_countries)

    mask = (
        (df['ORDERDATE'].dt.date >= start_date) &
        (df['ORDERDATE'].dt.date <= end_date) &
        (df['PRODUCTLINE'].isin(selected_products)) &
        (df['COUNTRY'].isin(selected_countries))
    )
    return df[mask].copy(), start_date, end_date

# -----------------------------------------------------------------------------
# 4. MAIN APP
# -----------------------------------------------------------------------------
def main():
    st.title("📊 Customer Segmentation Dashboard")
    st.markdown("### RFM Analysis & Clustering (K-Means)")

    raw_df = load_data()
    if raw_df.empty: return

    filtered_df, start_date, end_date = render_sidebar(raw_df)
    if filtered_df.empty:
        st.warning("No data available with current filters.")
        return

    # Compute RFM & Clusters
    with st.spinner('Computing Metrics...'):
        ref_date = pd.to_datetime(end_date) + dt.timedelta(days=1)
        rfm_df = compute_rfm(filtered_df, reference_date=ref_date)
        
        # Initialize rfm_view and transactions_view outside conditional blocks
        rfm_view = pd.DataFrame() 
        transactions_view = filtered_df.copy() # Start with filtered_df for transactions_view

        if not rfm_df.empty and len(rfm_df) >= K_CLUSTERS:
            rfm_df = perform_clustering(rfm_df, k=K_CLUSTERS)
            
            all_segments = sorted(rfm_df['Segment'].unique())
            selected_segments = st.sidebar.multiselect("Filter by Segment", all_segments, default=all_segments)
            rfm_view = rfm_df[rfm_df['Segment'].isin(selected_segments)]
            transactions_view = filtered_df[filtered_df['CUSTOMERNAME'].isin(rfm_view.index)]
        else:
            st.warning(f"Not enough data to perform clustering (Need at least {K_CLUSTERS} customers). Showing raw data.")
            rfm_view = rfm_df # If clustering not performed, rfm_view is just rfm_df
            if not rfm_view.empty and 'Segment' not in rfm_view.columns:
                rfm_view['Segment'] = 'Unassigned'


    # Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Overview", "EDA", "RFM Analysis", "Clustering", "Insights"
    ])

    # --- TAB 1: OVERVIEW ---
    with tab1:
        st.header("Key Performance Indicators")
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        total_rev = transactions_view['SALES'].sum()
        total_orders_unique = transactions_view['ORDERNUMBER'].nunique()
        kpi1.metric("Revenue", f"${total_rev:,.0f}")
        kpi2.metric("Orders", f"{total_orders_unique}")
        kpi3.metric("Customers", f"{transactions_view['CUSTOMERNAME'].nunique()}")
        kpi4.metric("Avg Order", f"${total_rev/total_orders_unique if total_orders_unique > 0 else 0:,.0f}")

        st.markdown("---")
        c1, c2 = st.columns([1, 2])
        with c1:
            st.subheader("Segment Distribution")
            if 'Segment' in rfm_view.columns and not rfm_view.empty:
                seg_counts = rfm_view['Segment'].value_counts().reset_index()
                seg_counts.columns = ['Segment', 'Count']
                fig_pie = px.pie(seg_counts, values='Count', names='Segment', color='Segment', color_discrete_map=SEGMENT_COLOR_MAP, hole=0.4)
                st.plotly_chart(fig_pie, use_container_width=True)
                
                if not seg_counts.empty:
                    top_seg = seg_counts.iloc[0]['Segment']
                    st.info(f"**Dominant Segment:** {top_seg} with {seg_counts.iloc[0]['Count']} customers.")
            else:
                st.write("No segment data available.")
        with c2:
            st.subheader("Segment Summary")
            if 'Segment' in rfm_view.columns and not rfm_view.empty:
                summary = rfm_view.groupby('Segment').agg({
                    'Recency':'mean',
                    'Frequency':'mean',
                    'Monetary':'mean',
                    'Cluster':'count'
                }).sort_values('Monetary', ascending=False)
                summary.rename(columns={'Cluster': 'Count'}, inplace=True)
                st.dataframe(summary.style.format("{:,.1f}"), use_container_width=True)
                st.caption("*Recency: Days since last order | Frequency: Total orders | Monetary: Total spend*")
            else:
                st.write("No segment summary available.")

    # --- TAB 2: EDA ---
    with tab2:
        st.header("Exploratory Analysis")
        
        if not transactions_view.empty:
            monthly = transactions_view.set_index('ORDERDATE').resample('ME')['SALES'].sum().reset_index()
            fig_trend = px.line(monthly, x='ORDERDATE', y='SALES', markers=True, title='Revenue Trend over Time')
            st.plotly_chart(fig_trend, use_container_width=True)
            if not monthly.empty:
                peak_month = monthly.loc[monthly['SALES'].idxmax()]
                st.markdown(f"**Insight:** The peak revenue occurred in **{peak_month['ORDERDATE'].strftime('%B %Y')}** with sales of **${peak_month['SALES']:,.0f}**.")
            
            st.markdown("---")
            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Revenue by Product Line")
                prod_sales = transactions_view.groupby('PRODUCTLINE')['SALES'].sum().reset_index().sort_values('SALES', ascending=False)
                fig_prod = px.bar(prod_sales, y='PRODUCTLINE', x='SALES', orientation='h', color='SALES', color_continuous_scale='Viridis', title='Revenue by Product Line')
                st.plotly_chart(fig_prod, use_container_width=True)
                if not prod_sales.empty:
                    top_prod = prod_sales.iloc[0]['PRODUCTLINE']
                    st.markdown(f"**Insight:** **{top_prod}** is the best-performing product line, accounting for **${prod_sales.iloc[0]['SALES']:,.0f}** in sales.")
            with c2:
                st.subheader("Numeric Correlations")
                corr_cols = ['SALES','QUANTITYORDERED','PRICEEACH','MSRP']
                corr_matrix = transactions_view[corr_cols].corr()
                fig_corr = px.imshow(corr_matrix, text_auto=True, title="Correlation Matrix of Numeric Variables", color_continuous_scale='RdBu_r')
                st.plotly_chart(fig_corr, use_container_width=True)
        else:
            st.write("No transactional data available for EDA.")

    # --- TAB 3: RFM ---
    with tab3:
        st.header("RFM Distributions")
        if not rfm_view.empty:
            c1, c2, c3 = st.columns(3)
            c1.plotly_chart(px.histogram(rfm_view, x='Recency', title='Recency Distribution', color_discrete_sequence=['#3498DB']), use_container_width=True)
            c2.plotly_chart(px.histogram(rfm_view, x='Frequency', title='Frequency Distribution', color_discrete_sequence=['#9B59B6']), use_container_width=True)
            c3.plotly_chart(px.histogram(rfm_view, x='Monetary', title='Monetary Distribution', color_discrete_sequence=['#2ECC71']), use_container_width=True)
            
            st.markdown("---")
            st.subheader("RFM by Segment (Boxplots)")
            metric = st.radio("Select Metric for Boxplot:", ["Recency", "Frequency", "Monetary"], horizontal=True, key="rfm_boxplot_metric")
            
            fig_box = px.box(rfm_view, x='Segment', y=metric, color='Segment', color_discrete_map=SEGMENT_COLOR_MAP, points="all", title=f'{metric} Distribution by Segment')
            st.plotly_chart(fig_box, use_container_width=True)
            
            if metric == "Recency":
                st.markdown("**Note:** Lower Recency values indicate more recent purchases. Customers with lower Recency are generally more engaged.")
            else:
                st.markdown(f"**Note:** Higher {metric} values indicate stronger customer engagement or spending.")
        else:
            st.write("No RFM data available for analysis.")

    # --- TAB 4: CLUSTERING ---
    with tab4:
        st.header("Cluster Analysis")
        if 'Cluster' in rfm_view.columns and not rfm_view.empty:
            cl_col1, cl_col2 = st.columns([2, 1])
            with cl_col1:
                st.subheader("3D Segment Visualization")
                fig_3d = px.scatter_3d(rfm_view, x='Recency', y='Frequency', z='Monetary',
                                    color='Segment', color_discrete_map=SEGMENT_COLOR_MAP,
                                    hover_name=rfm_view.index, opacity=0.7,
                                    title='Customer Segments in RFM Space')
                fig_3d.update_layout(margin=dict(l=0, r=0, b=0, t=0), height=500)
                st.plotly_chart(fig_3d, use_container_width=True)
            with cl_col2:
                st.subheader("Cluster Profiles (Snake Plot)")
                if 'R_scaled' in rfm_view.columns:
                    snake_data = rfm_view.groupby('Segment')[['R_scaled', 'F_scaled', 'M_scaled']].mean().reset_index()
                    snake_melt = snake_data.melt(id_vars='Segment', var_name='Metric', value_name='Standardized Value')
                    
                    fig_snake = px.line(snake_melt, x='Metric', y='Standardized Value', color='Segment', 
                                        color_discrete_map=SEGMENT_COLOR_MAP, markers=True, title='Standardized RFM Values by Segment')
                    st.plotly_chart(fig_snake, use_container_width=True)
                else:
                    st.write("Standardized data not available for Snake Plot.")

            st.markdown("---")
            st.subheader("Segment Attributes (Radar Chart)")
            radar_df = rfm_view[['Recency', 'Frequency', 'Monetary']].copy()
            # Normalize each column independently for radar chart scale 0-1
            # Handle division by zero if min==max
            radar_norm = radar_df.apply(lambda x: (x - x.min()) / (x.max() - x.min()) if x.max() != x.min() else 0)
            radar_norm['Segment'] = rfm_view['Segment']
            radar_avg = radar_norm.groupby('Segment').mean().reset_index()
            radar_melt = radar_avg.melt(id_vars='Segment', var_name='Metric', value_name='Value')
            
            fig_radar = px.line_polar(radar_melt, r='Value', theta='Metric', line_close=True, 
                                      color='Segment', color_discrete_map=SEGMENT_COLOR_MAP,
                                      title='Average Normalized RFM per Segment')
            fig_radar.update_traces(fill='toself')
            st.plotly_chart(fig_radar, use_container_width=True)
        else:
            st.write("Clustering could not be performed or no segment data to display.")

    # --- TAB 5: INSIGHTS ---
    with tab5:
        st.header("Insights & Recommendations")
        
        if 'Segment' in rfm_view.columns and not rfm_view.empty:
            rev_contrib = rfm_view.groupby('Segment')['Monetary'].sum().sort_values(ascending=False)
            total_monetary = rev_contrib.sum()
            
            st.subheader("Revenue Contribution by Segment")
            fig_pareto = px.bar(rev_contrib, y=rev_contrib.index, x=rev_contrib.values, orientation='h',
                                color=rev_contrib.index, color_discrete_map=SEGMENT_COLOR_MAP,
                                text=rev_contrib.apply(lambda x: f"{x/total_monetary:.1%}" if total_monetary > 0 else "0%"),
                                title="Monetary Contribution by Customer Segment")
            st.plotly_chart(fig_pareto, use_container_width=True)
            
            # Programmatic Insights & Recommendations
            st.subheader("Strategic Insights")
            
            if not rev_contrib.empty and total_monetary > 0:
                best_segment = rev_contrib.idxmax()
                st.success(f"**Key Insight:** The **{best_segment}** segment is your most valuable, contributing **{rev_contrib.max()/total_monetary:.1%}** of the total revenue.")
            
            if "Champions" in rfm_view['Segment'].unique():
                st.markdown("🌟 **Champions**: Your most loyal and high-spending customers. Focus on retention, reward programs, and early access to new products.")
            if "Potential Loyalists" in rfm_view['Segment'].unique():
                st.markdown("📈 **Potential Loyalists**: These customers are recent and show promise. Nurture them with personalized offers and encourage repeat purchases to move them to Champions.")
            if "At Risk" in rfm_view['Segment'].unique():
                st.markdown("⚠️ **At Risk**: Customers who used to buy frequently and spend a lot but haven't recently. Implement win-back campaigns with targeted promotions or personalized communication.")
            if "Lost" in rfm_view['Segment'].unique():
                st.markdown("📉 **Lost**: Least engaged, haven't purchased in a long time. Consider re-engagement campaigns with strong incentives, or low-cost outreach to understand their reasons for churn.")

            st.markdown("---")
            
            # --- ELBOW PLOT (DIAGNOSTIC) ---
            with st.expander("Show Clustering Diagnostics (Elbow Method)"):
                st.markdown("The **Elbow Method** helps in determining the optimal number of clusters ($k$) for K-Means. We look for the 'elbow' point where the rate of decrease in inertia (sum of squared distances from samples to their closest cluster center) slows down significantly.")
                
                elbow_inertia = compute_elbow_data(rfm_df, max_k=10)
                if elbow_inertia:
                    fig_elbow = px.line(x=range(1, len(elbow_inertia) + 1), y=elbow_inertia, markers=True, 
                                        labels={'x': 'Number of Clusters (k)', 'y': 'Inertia'},
                                        title='Elbow Method for Optimal k')
                    # Mark k=4 chosen
                    fig_elbow.add_vline(x=K_CLUSTERS, line_dash="dash", line_color="red", annotation_text=f"Selected k={K_CLUSTERS}", annotation_position="top right")
                    st.plotly_chart(fig_elbow, use_container_width=True)
                else:
                    st.write("Not enough data to compute Elbow Method for diagnostics.")
        else:
            st.write("No segment data available for insights and recommendations.")

if __name__ == "__main__":
    main()
