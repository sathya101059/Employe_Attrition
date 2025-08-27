import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned data
def load_data(path="data/cleaned_employee_data.csv"):
    print("📂 Loading cleaned dataset...")
    return pd.read_csv(path)

# Plot class distribution of Attrition
def plot_attrition_distribution(df):
    print("\n📊 Plotting Attrition Distribution...")
    plt.figure(figsize=(6, 4))
    sns.countplot(x='Attrition', data=df)
    plt.title('Attrition Distribution')
    plt.xlabel('Attrition (0 = Stayed, 1 = Left)')
    plt.ylabel('Number of Employees')
    plt.savefig("eda_outputs/attrition_distribution.png")
    plt.close()

# Compare numerical features by attrition status
def plot_boxplots(df, features):
    print("📊 Plotting boxplots for selected features...")
    for feature in features:
        plt.figure(figsize=(6, 4))
        sns.boxplot(x='Attrition', y=feature, data=df)
        plt.title(f'{feature} vs Attrition')
        plt.savefig(f"eda_outputs/{feature}_vs_attrition.png")
        plt.close()

# Main EDA function
def main():
    os.makedirs("eda_outputs", exist_ok=True)
    df = load_data()

    print("\n✅ Data Loaded. Shape:", df.shape)

    # 1. Attrition distribution
    plot_attrition_distribution(df)

    # 2. Boxplots for numeric comparison
    selected_features = ['Age', 'MonthlyIncome', 'TotalWorkingYears', 'YearsAtCompany']
    plot_boxplots(df, selected_features)

    print("✅ EDA Completed. Visuals saved in 'eda_outputs/' folder.")

# Entry point
if __name__ == "__main__":
    main()
