
from pathlib import Path
import re
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ============================================================
# TELECOM CUSTOMER CHURN: PROBABILITY FROM CUSTOMER RECORDS
# Complete assignment implementation - all 8 requirements
# ============================================================

st.set_page_config(
    page_title="Telecom Churn Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------- UI DESIGN --------------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #101827, #172b42);
    color: #f1f5f9;
}
[data-testid="stSidebar"] {
    background: #142338;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}
h1, h2, h3 {
    color: #f8fafc !important;
}
[data-testid="stMetric"] {
    background: #203750;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #36516d;
}
[data-testid="stMetricValue"] {
    color: #38bdf8;
}
div[data-testid="stAlert"] {
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# -------------------- PROJECT PATH --------------------

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "Telco_customer_churn.xlsx"

# -------------------- HELPER FUNCTIONS --------------------

def normalize_name(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())

def find_column(data, candidates):
    lookup = {
        normalize_name(column): column
        for column in data.columns
    }

    for candidate in candidates:
        key = normalize_name(candidate)
        if key in lookup:
            return lookup[key]

    return None

def convert_churn(values):
    """Convert churn labels into binary values: Yes=1, No=0."""

    numeric = pd.to_numeric(values, errors="coerce")

    if numeric.notna().sum() > 0:
        unique_values = set(numeric.dropna().unique())

        if unique_values.issubset({0, 1, 0.0, 1.0}):
            return numeric

    text = values.astype(str).str.strip().str.lower()

    mapping = {
        "yes": 1,
        "no": 0,
        "true": 1,
        "false": 0,
        "1": 1,
        "0": 0,
        "churned": 1,
        "not churned": 0
    }

    return text.map(mapping)

def probability_table(data, group_column):
    """Calculate P(Churn | Group) for every group."""

    temp = data[[group_column, "Churn_Binary"]].copy()

    temp[group_column] = (
        temp[group_column]
        .fillna("Unknown")
        .astype(str)
    )

    result = (
        temp.groupby(group_column, observed=True)
        .agg(
            Total_Customers=("Churn_Binary", "count"),
            Churned_Customers=("Churn_Binary", "sum")
        )
        .reset_index()
    )

    result["Churn_Probability"] = (
        result["Churned_Customers"]
        / result["Total_Customers"]
    )

    result["Churn_Percentage"] = (
        result["Churn_Probability"] * 100
    )

    return result.sort_values(
        "Churn_Probability",
        ascending=False
    )

def probability_chart(data, group_column, title):
    result = probability_table(data, group_column)

    fig = px.bar(
        result,
        x=group_column,
        y="Churn_Percentage",
        text="Churn_Percentage",
        color="Churn_Percentage",
        color_continuous_scale="Blues",
        title=title
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig.update_layout(
        template="plotly_dark",
        plot_bgcolor="#172b42",
        paper_bgcolor="#172b42",
        yaxis_title="Conditional Churn Probability (%)",
        xaxis_title=group_column,
        showlegend=False
    )

    return fig

# -------------------- SIDEBAR --------------------

st.sidebar.title("📊 Telecom Analytics")

st.sidebar.markdown("---")
st.sidebar.subheader("Dataset Upload")

uploaded_file = st.sidebar.file_uploader(
    "Upload Telecom Excel Dataset",
    type=["xlsx", "xls"]
)

# -------------------- AUTOMATIC DATA LOADING --------------------

try:

    if uploaded_file is not None:
        df = pd.read_excel(uploaded_file)
        dataset_name = uploaded_file.name

    elif DATASET_PATH.exists():
        df = pd.read_excel(DATASET_PATH)
        dataset_name = DATASET_PATH.name

    else:
        st.title("📊 Telecom Customer Churn Analytics")

        st.error(
            "Dataset not found. Place "
            "Telco_customer_churn.xlsx inside the dataset folder."
        )

        st.info(
            "Expected location: "
            "telecom company/dataset/Telco_customer_churn.xlsx"
        )

        st.stop()

except Exception as error:
    st.error(f"Unable to load Excel dataset: {error}")
    st.stop()

# -------------------- DATA VALIDATION --------------------

df.columns = df.columns.astype(str).str.strip()

churn_value_col = find_column(
    df,
    ["Churn_Value"]
)

churn_label_col = find_column(
    df,
    ["Churn_Label", "Churn", "Exited"]
)

contract_col = find_column(
    df,
    ["Contract", "Contract_Type", "ContractType"]
)

internet_col = find_column(
    df,
    ["Internet_Service", "InternetService"]
)

tenure_col = find_column(
    df,
    ["Tenure_Months", "Tenure_Month", "Tenure"]
)

monthly_col = find_column(
    df,
    ["Monthly_Charges", "MonthlyCharges"]
)

# Prefer Churn_Value; use Churn_Label if necessary.
churn_source = churn_value_col or churn_label_col

if churn_source is None:
    st.error(
        "Churn column not found. Expected Churn_Value "
        "or Churn_Label."
    )

    st.write("Available columns:", df.columns.tolist())
    st.stop()

if contract_col is None:
    st.warning("Contract column not found.")

if internet_col is None:
    st.warning("Internet_Service column not found.")

if tenure_col is None:
    st.warning("Tenure_Months column not found.")

# Create a standardized churn column.
df["Churn_Binary"] = convert_churn(df[churn_source])

# Remove records without valid churn information.
df = df.dropna(subset=["Churn_Binary"]).copy()

df["Churn_Binary"] = df["Churn_Binary"].astype(int)

if df.empty:
    st.error("No valid churn records found.")
    st.stop()

if not df["Churn_Binary"].isin([0, 1]).all():
    st.error("Churn data must contain only Yes/No or 1/0.")
    st.stop()

# Create tenure groups BEFORE probability calculations.
if tenure_col is not None:

    df[tenure_col] = pd.to_numeric(
        df[tenure_col],
        errors="coerce"
    )

    df["Tenure Group"] = pd.cut(
        df[tenure_col],
        bins=[-np.inf, 12, 24, 48, np.inf],
        labels=[
            "0-12 Months",
            "13-24 Months",
            "25-48 Months",
            "49+ Months"
        ]
    )

# -------------------- SIDEBAR STATUS --------------------

st.sidebar.success("Excel dataset loaded successfully!")

st.sidebar.write(f"Dataset: {dataset_name}")
st.sidebar.write(f"Valid records: {len(df):,}")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "🚀 Navigation",
    [
        "Overview",
        "Customer Analysis",
        "Churn Analysis",
        "Probability Analysis",
        "Simulation",
        "Dataset Explorer"
    ]
)

# -------------------- MAIN HEADER --------------------

st.title("📊 TELECOM CUSTOMER CHURN ANALYTICS")

st.markdown(
    "Customer Behaviour | Statistical Analysis | "
    "Probability | Simulation"
)

st.markdown("---")

# -------------------- OVERALL CALCULATIONS --------------------

total_customers = len(df)

churned_customers = int(
    df["Churn_Binary"].sum()
)

retained_customers = (
    total_customers - churned_customers
)

overall_probability = (
    churned_customers / total_customers
)

retention_probability = (
    retained_customers / total_customers
)

# ============================================================
# PAGE 1: OVERVIEW
# ============================================================

if page == "Overview":

    st.header("📌 Customer Churn Overview")

    st.caption(
        "Summary of historical telecom customer records."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Customers",
        f"{total_customers:,}"
    )

    c2.metric(
        "Churned Customers",
        f"{churned_customers:,}"
    )

    c3.metric(
        "Retained Customers",
        f"{retained_customers:,}"
    )

    c4.metric(
        "Overall Churn Probability",
        f"{overall_probability:.2%}"
    )

    st.markdown("---")

    left, right = st.columns(2)

    with left:

        st.subheader("Customer Churn Distribution")

        fig = px.pie(
            names=["Churned", "Retained"],
            values=[
                churned_customers,
                retained_customers
            ],
            hole=0.55,
            color_discrete_sequence=[
                "#ef4444",
                "#38bdf8"
            ]
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#172b42"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        st.subheader("Overall Probability")

        probability_data = pd.DataFrame({
            "Customer Status": [
                "Churned",
                "Retained"
            ],
            "Probability": [
                overall_probability,
                retention_probability
            ]
        })

        fig = px.bar(
            probability_data,
            x="Customer Status",
            y="Probability",
            text="Probability",
            color="Customer Status",
            color_discrete_map={
                "Churned": "#ef4444",
                "Retained": "#38bdf8"
            }
        )

        fig.update_traces(
            texttemplate="%{text:.2%}",
            textposition="outside"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#172b42"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.info(
        f"P(Churn) = {churned_customers:,} / "
        f"{total_customers:,} = "
        f"{overall_probability:.4f}"
    )

    st.markdown("### Interpretation")

    st.write(
        f"Out of {total_customers:,} valid customer records, "
        f"{churned_customers:,} customers churned. "
        f"The observed overall churn probability is "
        f"{overall_probability:.2%}."
    )

# ============================================================
# PAGE 2: CUSTOMER ANALYSIS
# ============================================================

elif page == "Customer Analysis":

    st.header("👥 Customer Analysis")

    if contract_col is not None:

        st.subheader("Customer Distribution by Contract")

        contract_counts = (
            df[contract_col]
            .fillna("Unknown")
            .value_counts()
            .reset_index()
        )

        contract_counts.columns = [
            "Contract",
            "Customers"
        ]

        fig = px.bar(
            contract_counts,
            x="Contract",
            y="Customers",
            text="Customers",
            color="Customers",
            color_continuous_scale="Blues"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#172b42"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    if internet_col is not None:

        st.subheader("Internet Service Distribution")

        service_counts = (
            df[internet_col]
            .fillna("Unknown")
            .value_counts()
            .reset_index()
        )

        service_counts.columns = [
            "Internet Service",
            "Customers"
        ]

        fig = px.pie(
            service_counts,
            names="Internet Service",
            values="Customers",
            hole=0.45
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#172b42"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    if tenure_col is not None:

        st.subheader("Customer Tenure Distribution")

        fig = px.histogram(
            df.dropna(subset=[tenure_col]),
            x=tenure_col,
            nbins=25,
            color_discrete_sequence=["#38bdf8"]
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#172b42",
            xaxis_title="Tenure in Months",
            yaxis_title="Customer Count"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    if monthly_col is not None:

        st.subheader("Monthly Charges Summary")

        df[monthly_col] = pd.to_numeric(
            df[monthly_col],
            errors="coerce"
        )

        st.dataframe(
            df[monthly_col].describe().to_frame(),
            use_container_width=True
        )

# ============================================================
# PAGE 3: CHURN ANALYSIS
# ============================================================

elif page == "Churn Analysis":

    st.header("📉 Churn Analysis")

    if contract_col is not None:

        st.subheader("Churn by Contract Type")

        st.plotly_chart(
            probability_chart(
                df,
                contract_col,
                "Churn Rate by Contract Type"
            ),
            use_container_width=True
        )

        st.dataframe(
            probability_table(df, contract_col),
            use_container_width=True,
            hide_index=True
        )

    if internet_col is not None:

        st.subheader("Churn by Internet Service")

        st.plotly_chart(
            probability_chart(
                df,
                internet_col,
                "Churn Rate by Internet Service"
            ),
            use_container_width=True
        )

        st.dataframe(
            probability_table(df, internet_col),
            use_container_width=True,
            hide_index=True
        )

    if "Tenure Group" in df.columns:

        st.subheader("Churn by Tenure Group")

        st.plotly_chart(
            probability_chart(
                df.dropna(subset=["Tenure Group"]),
                "Tenure Group",
                "Churn Rate by Tenure Group"
            ),
            use_container_width=True
        )

# ============================================================
# PAGE 4: PROBABILITY ANALYSIS
# ============================================================

elif page == "Probability Analysis":

    st.header("🎯 Probability Analysis")

    st.markdown(
        "Calculate overall and conditional probabilities "
        "using historical customer records."
    )

    # REQUIREMENT 1
    st.subheader("1. Overall Churn Probability")

    st.latex(
        r"P(Churn)=\\frac{\\text{Churned Customers}}"
        r"{\\text{Total Valid Customers}}"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Customers",
        f"{total_customers:,}"
    )

    col2.metric(
        "Churned Customers",
        f"{churned_customers:,}"
    )

    col3.metric(
        "P(Churn)",
        f"{overall_probability:.4f}"
    )

    st.info(
        f"P(Churn) = {churned_customers} / "
        f"{total_customers} = "
        f"{overall_probability:.4f} "
        f"({overall_probability:.2%})"
    )

    st.markdown("---")

    # REQUIREMENT 2
    st.subheader(
        "2. Conditional Probability by Contract Type"
    )

    if contract_col is not None:

        st.latex(
            r"P(Churn\\mid Contract)= "
            r"\\frac{\\text{Churned Customers in Contract}}"
            r"{\\text{Total Customers in Contract}}"
        )

        contract_result = probability_table(
            df,
            contract_col
        )

        st.dataframe(
            contract_result,
            use_container_width=True,
            hide_index=True
        )

        st.plotly_chart(
            probability_chart(
                df,
                contract_col,
                "Conditional Churn Probability by Contract"
            ),
            use_container_width=True
        )

        highest_contract = contract_result.iloc[0]

        st.success(
            f"Highest observed churn rate: "
            f"{highest_contract[contract_col]} "
            f"({highest_contract['Churn_Percentage']:.2f}%)"
        )

    else:
        st.warning("Contract column is unavailable.")

    st.markdown("---")

    # REQUIREMENT 3
    st.subheader(
        "3. Conditional Probability by Other Customer Groups"
    )

    group_options = []

    if internet_col is not None:
        group_options.append(internet_col)

    if "Tenure Group" in df.columns:
        group_options.append("Tenure Group")

    if group_options:

        selected_group = st.selectbox(
            "Select customer group",
            group_options
        )

        group_data = df.dropna(
            subset=[selected_group]
        )

        other_result = probability_table(
            group_data,
            selected_group
        )

        st.dataframe(
            other_result,
            use_container_width=True,
            hide_index=True
        )

        st.plotly_chart(
            probability_chart(
                group_data,
                selected_group,
                f"Churn Probability by {selected_group}"
            ),
            use_container_width=True
        )

        highest_group = other_result.iloc[0]

        st.success(
            f"Highest observed churn group: "
            f"{highest_group[selected_group]} "
            f"({highest_group['Churn_Percentage']:.2f}%)"
        )

    else:
        st.warning(
            "No additional customer grouping columns found."
        )

    st.markdown("---")

    # REQUIREMENT 4
    st.subheader(
        "4. Comparison of Conditional Probabilities"
    )

    comparison_results = []

    if contract_col is not None:

        temp = probability_table(
            df,
            contract_col
        )

        for _, row in temp.iterrows():

            comparison_results.append({
                "Group Type": "Contract",
                "Group": row[contract_col],
                "Customers": row["Total_Customers"],
                "Churn Probability": row["Churn_Probability"],
                "Churn Percentage": row["Churn_Percentage"]
            })

    if internet_col is not None:

        temp = probability_table(
            df,
            internet_col
        )

        for _, row in temp.iterrows():

            comparison_results.append({
                "Group Type": "Internet Service",
                "Group": row[internet_col],
                "Customers": row["Total_Customers"],
                "Churn Probability": row["Churn_Probability"],
                "Churn Percentage": row["Churn_Percentage"]
            })

    if "Tenure Group" in df.columns:

        temp = probability_table(
            df.dropna(subset=["Tenure Group"]),
            "Tenure Group"
        )

        for _, row in temp.iterrows():

            comparison_results.append({
                "Group Type": "Tenure",
                "Group": row["Tenure Group"],
                "Customers": row["Total_Customers"],
                "Churn Probability": row["Churn_Probability"],
                "Churn Percentage": row["Churn_Percentage"]
            })

    if comparison_results:

        comparison_df = pd.DataFrame(
            comparison_results
        )

        st.dataframe(
            comparison_df,
            use_container_width=True,
            hide_index=True
        )

        fig = px.bar(
            comparison_df,
            x="Group",
            y="Churn Percentage",
            color="Group Type",
            barmode="group",
            hover_data=["Customers"],
            title="Conditional Probability Comparison"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#172b42"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.download_button(
            "Download Probability Comparison CSV",
            comparison_df.to_csv(index=False),
            file_name="probability_comparison.csv",
            mime="text/csv"
        )

    st.markdown("---")

    # REQUIREMENT 5
    st.subheader(
        "5. Independence Analysis"
    )

    st.write(
        "Two variables appear independent when the conditional "
        "probability of churn across their groups is approximately "
        "equal to the overall churn probability."
    )

    st.latex(
        r"P(Churn\\mid Group)=P(Churn)"
    )

    independence_groups = []

    for group_column in [
        contract_col,
        internet_col,
        "Tenure Group"
    ]:

        if group_column is None:
            continue

        if group_column not in df.columns:
            continue

        temp = probability_table(
            df.dropna(subset=[group_column]),
            group_column
        )

        spread = (
            temp["Churn_Probability"].max()
            - temp["Churn_Probability"].min()
        )

        independence_groups.append({
            "Variable": group_column,
            "Minimum Churn Rate": temp[
                "Churn_Probability"
            ].min(),
            "Maximum Churn Rate": temp[
                "Churn_Probability"
            ].max(),
            "Difference": spread
        })

    if independence_groups:

        independence_df = pd.DataFrame(
            independence_groups
        )

        st.dataframe(
            independence_df,
            use_container_width=True,
            hide_index=True
        )

        st.write(
            "Compare the conditional rates with the overall "
            "churn probability. Similar rates are consistent "
            "with independence; noticeable differences suggest "
            "an association."
        )

        st.warning(
            "These are descriptive comparisons. Differences "
            "alone do not establish causation or statistically "
            "prove dependence."
        )

# ============================================================
# PAGE 5: SIMULATION
# ============================================================

elif page == "Simulation":

    st.header("🎲 Customer Churn Probability Simulation")

    st.write(
        "Use the observed historical churn probability to "
        "simulate 1,000 customers and repeat the experiment "
        "to study variation."
    )

    st.markdown("---")

    # REQUIREMENT 6

    st.subheader(
        "6. Simulation of 1,000 Customers"
    )

    st.latex(
        r"X\\sim Binomial(n=1000,p=P(Churn))"
    )

    st.metric(
        "Observed Churn Probability",
        f"{overall_probability:.4f}"
    )

    seed = st.number_input(
        "Random seed",
        min_value=0,
        max_value=999999,
        value=42,
        step=1
    )

    rng = np.random.default_rng(int(seed))

    simulated_customers = rng.binomial(
        1,
        overall_probability,
        size=1000
    )

    simulated_churn = int(
        simulated_customers.sum()
    )

    simulated_retained = (
        1000 - simulated_churn
    )

    simulated_probability = (
        simulated_churn / 1000
    )

    a, b, c = st.columns(3)

    a.metric(
        "Simulated Customers",
        "1,000"
    )

    b.metric(
        "Simulated Churned",
        simulated_churn
    )

    c.metric(
        "Simulated Churn Proportion",
        f"{simulated_probability:.2%}"
    )

    simulation_summary = pd.DataFrame({
        "Customer Status": [
            "Churned",
            "Retained"
        ],
        "Count": [
            simulated_churn,
            simulated_retained
        ]
    })

    fig = px.pie(
        simulation_summary,
        names="Customer Status",
        values="Count",
        hole=0.5,
        color_discrete_sequence=[
            "#ef4444",
            "#38bdf8"
        ],
        title="One Simulation: 1,000 Customers"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#172b42"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.info(
        f"Expected churned customers = "
        f"1000 × {overall_probability:.4f} = "
        f"{1000 * overall_probability:.2f}. "
        f"Actual simulated count = {simulated_churn}."
    )

    st.markdown("---")

    # REQUIREMENT 7

    st.subheader(
        "7. Repeated Simulation and Variation"
    )

    number_of_trials = st.slider(
        "Number of repeated simulations",
        min_value=100,
        max_value=2000,
        value=500,
        step=100
    )

    repeated_counts = rng.binomial(
        n=1000,
        p=overall_probability,
        size=number_of_trials
    )

    repeated_proportions = (
        repeated_counts / 1000
    )

    repeated_df = pd.DataFrame({
        "Trial": np.arange(
            1,
            number_of_trials + 1
        ),
        "Churned Customers": repeated_counts,
        "Churn Proportion": repeated_proportions
    })

    mean_count = np.mean(repeated_counts)
    std_count = np.std(repeated_counts, ddof=1)

    x1, x2, x3 = st.columns(3)

    x1.metric(
        "Mean Simulated Churn",
        f"{mean_count:.2f}"
    )

    x2.metric(
        "Standard Deviation",
        f"{std_count:.2f}"
    )

    x3.metric(
        "Observed Churn Rate",
        f"{overall_probability:.2%}"
    )

    fig = px.histogram(
        repeated_df,
        x="Churned Customers",
        nbins=30,
        title="Variation Across Repeated Simulations",
        color_discrete_sequence=["#38bdf8"]
    )

    fig.add_vline(
        x=1000 * overall_probability,
        line_dash="dash",
        line_color="red",
        annotation_text="Expected count"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#172b42",
        xaxis_title="Simulated Churned Customers",
        yaxis_title="Number of Trials"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        repeated_df.describe(),
        use_container_width=True
    )

    st.download_button(
        "Download Simulation Results",
        repeated_df.to_csv(index=False),
        file_name="simulation_results.csv",
        mime="text/csv"
    )

    st.markdown("---")

    # REQUIREMENT 8

    st.subheader(
        "8. Simulated Churn Proportions and Convergence"
    )

    cumulative_proportions = (
        np.cumsum(simulated_customers)
        / np.arange(1, 1001)
    )

    convergence_df = pd.DataFrame({
        "Customer Number": np.arange(1, 1001),
        "Cumulative Churn Proportion": (
            cumulative_proportions
        )
    })

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=convergence_df["Customer Number"],
            y=convergence_df[
                "Cumulative Churn Proportion"
            ],
            mode="lines",
            name="Simulated proportion",
            line=dict(color="#38bdf8", width=2)
        )
    )

    fig.add_hline(
        y=overall_probability,
        line_dash="dash",
        line_color="#ef4444",
        annotation_text="Observed probability"
    )

    fig.update_layout(
        title="Convergence of Simulated Churn Proportion",
        xaxis_title="Number of Simulated Customers",
        yaxis_title="Cumulative Churn Proportion",
        template="plotly_dark",
        paper_bgcolor="#172b42"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.write(
        "The cumulative simulated churn proportion fluctuates "
        "as customers are added. It generally moves toward "
        "the observed probability as the simulation size grows."
    )

    st.success(
        "All simulation requirements have been implemented."
    )

# ============================================================
# PAGE 6: DATASET EXPLORER
# ============================================================

elif page == "Dataset Explorer":

    st.header("🗂️ Dataset Explorer")

    st.subheader("Dataset Information")

    a, b, c = st.columns(3)

    a.metric(
        "Rows",
        f"{df.shape[0]:,}"
    )

    b.metric(
        "Columns",
        df.shape[1]
    )

    c.metric(
        "Missing Values",
        f"{df.isna().sum().sum():,}"
    )

    st.markdown("---")

    st.subheader("Available Dataset Columns")

    st.write(df.columns.tolist())

    st.subheader("Customer Records")

    st.dataframe(
        df.drop(columns=["Churn_Binary"], errors="ignore"),
        use_container_width=True,
        height=400
    )

    st.subheader("Statistical Summary")

    st.dataframe(
        df.describe(include="all").transpose(),
        use_container_width=True
    )

    st.subheader("Missing Value Analysis")

    missing_df = (
        df.isna()
        .sum()
        .reset_index()
    )

    missing_df.columns = [
        "Column",
        "Missing Values"
    ]

    st.dataframe(
        missing_df,
        use_container_width=True,
        hide_index=True
    )

# -------------------- FOOTER --------------------

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#94a3b8;">
        Telecom Customer Churn Analytics |
        Probability from Customer Records |
        Built using Python, Pandas, NumPy, Streamlit and Plotly
    </div>
    """,
    unsafe_allow_html=True
)