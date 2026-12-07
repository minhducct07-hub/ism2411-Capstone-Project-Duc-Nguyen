#ISM2411 Finance Capstone | Duc Nguyen | December 6, 2026

#1. Which industries made or lost the most money?
#2. Did higher rates cover losses on loans with lower credit scores?
#3. How do loan size and default losses relate?

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# 1. LOAD
folder = Path(__file__).resolve().parent
charts = folder / "charts"
charts.mkdir(exist_ok=True)
df = pd.read_csv(folder / "data" / "capstone_finance.csv")
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isna().sum())
print(df.describe())

# 2. CLEAN
# Standardize headers so the column names are easy to use in Python.
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Drop exact copies so each loan counts once.
df = df.drop_duplicates().copy()

# Read all valid date formats and leave unknown dates blank.
# These questions do not group loans by date, so those loans can stay.
df["application_date"] = pd.to_datetime(
    df["application_date"], format="mixed", errors="coerce", dayfirst=False
)

# Turn currency text into numbers and keep the minus sign on default losses.
for column in ["loan_amount", "profit"]:
    df[column] = df[column].str.replace("$", "", regex=False)
    df[column] = df[column].str.replace(",", "", regex=False).astype(float)

# Check the labels after fixing case and spaces, then correct the two typos.
df["industry"] = df["industry"].str.strip().str.title()
print(df["industry"].value_counts())
df["industry"] = df["industry"].replace({
    "Resturants": "Restaurants", "Constrction": "Construction"
})

# Label missing regions and keep blank scores so we do not guess a risk band.
df["region"] = df["region"].fillna("Unknown")
df["credit_score"] = df["credit_score"].astype("Int64")

# Clear 9999 (a placeholder) and 0 (unverified) while keeping the loans.
df["employees"] = df["employees"].astype("Int64").replace({0: pd.NA, 9999: pd.NA})

# 3. DERIVED COLUMNS
df["is_default"] = df["loan_status"] == "Default"
df["default_loss"] = df["profit"].clip(upper=0).abs()
df["positive_profit"] = df["profit"].clip(lower=0)
df["credit_score_band"] = pd.cut(
    df["credit_score"], bins=[300, 619, 659, 699, 739, 850],
    labels=["Below 620", "620–659", "660–699", "700–739", "740+"],
    include_lowest=True
)
df["loan_size_band"] = pd.cut(
    df["loan_amount"], bins=[0, 50000, 100000, 150000, 250000, float("inf")],
    labels=["$50K or less", ">$50K to $100K", ">$100K to $150K",
            ">$150K to $250K", "Over $250K"]
)

# 4. DESCRIPTIVE SUMMARY
print("\nClean loans:", len(df))
print(df[["loan_amount", "interest_rate", "profit"]].describe().round(2))
print("Net portfolio profit (USD):", round(df["profit"].sum(), 2))
print("Default rate (%):", round(df["is_default"].mean() * 100, 2))
total_loss = df["default_loss"].sum()
plt.switch_backend("Agg")  # Save charts without opening windows.
plt.rcParams["text.parse_math"] = False  # Show dollar signs as regular text.

# 5. BUSINESS QUESTION 1
# Which industries made or lost the most money?
industry = df.groupby("industry")
industry_profit = industry["profit"].sum().sort_values()
print("\nQ1. Net profit by industry (USD):\n", industry_profit.round(2))
print("Restaurants' share of loans (%):", round(100 * industry.size()["Restaurants"] / len(df), 2))
print("Restaurants' share of losses (%):", round(100 * industry["default_loss"].sum()["Restaurants"] / total_loss, 2))

(industry_profit / 1000000).plot.barh(color="#146D6A", figsize=(8, 4))
plt.axvline(0, color="black")
plt.title("Restaurants had the largest net loss")
plt.xlabel("Net profit to date (USD millions)")
plt.ylabel("Industry")
plt.tight_layout()
plt.savefig(charts / "01_industry_net_profit.png", dpi=150)
plt.close() 
# Restaurants lost $4.61M net. Technology earned $1.97M net.

# 6. BUSINESS QUESTION 2
# Did higher rates cover losses on loans with lower credit scores?
# groupby skips blank credit bands, so only loans with a score are used here.
score = df.groupby("credit_score_band", observed=True)
average_rate = score["interest_rate"].mean()  # This column is already a percentage.
profit_pct = 100 * score["profit"].sum() / score["loan_amount"].sum()
default_pct = 100 * score["is_default"].mean()
print("\nQ2. Average interest rate (%):\n", average_rate.round(2))
print("Net profit / original principal (%):\n", profit_pct.round(2))
print("Default rate by credit score (%):\n", default_pct.round(2))

profit_pct.plot.bar(color="#315F90", rot=0, figsize=(8, 3.5))
plt.axhline(0, color="black")
plt.title("Loans below 620 lost 6.58% of original principal")
plt.xlabel("Credit score band")
plt.ylabel("Net profit / original principal (%)")
plt.tight_layout()
plt.savefig(charts / "02_credit_score_profit.png", dpi=150)
plt.close()
# Loans below 620 averaged 13.78% interest and still lost 6.58% of principal.

default_pct.plot.bar(color="#B84E3A", rot=0, figsize=(8, 3.5))
plt.title("Default rates fell as credit scores rose")
plt.xlabel("Credit score band")
plt.ylabel("Loans in default (%)")
plt.tight_layout()
plt.savefig(charts / "03_credit_score_defaults.png", dpi=150)
plt.close()
# The default rate was 26.6% below 620 and 3.4% at 740 or higher.

# 7. BUSINESS QUESTION 3
# How do loan size and default losses relate?
size = df.groupby("loan_size_band", observed=True)
shares = pd.DataFrame({
    "Share of loans": 100 * size.size() / len(df),
    "Share of default losses": 100 * size["default_loss"].sum() / total_loss
})
print("\nQ3. Loan and loss shares by size (%):\n", shares.round(2))

shares.plot.barh(color=["#315F90", "#B84E3A"], figsize=(8, 4))
plt.title("Loans over $250K accounted for 20% of default losses")
plt.xlabel("Share of portfolio total (%)")
plt.ylabel("Original loan amount (USD)")
plt.tight_layout()
plt.savefig(charts / "04_loan_size_loss_concentration.png", dpi=150)
plt.close()
# Loans over $250K made up 6.7% of loans and 20.0% of default-loss dollars.

# 8. SAVE CLEAN DATA
df.to_csv(folder / "data" / "clean_data.csv", index=False, date_format="%Y-%m-%d")
print("\nDone. Check the data and charts folders.")
