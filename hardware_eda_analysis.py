"""
Week 2: Exploratory Data Analysis and Visualization for Hardware Components
Run this file in the same folder as hardware_components_dataset.csv.
Install: pip install pandas numpy matplotlib seaborn
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("hardware_components_dataset.csv", parse_dates=["Timestamp"])
metrics = ["Voltage_V", "Current_A", "Temperature_C", "Signal_Strength_pct"]

# Inspect data quality and calculate descriptive statistics
print(df.head())
print(df.info())
print("Missing values:\n", df.isnull().sum())
print("Duplicate rows:", df.duplicated().sum())
print(df[metrics].describe())
print(df.groupby("Component")[metrics].mean())

# Illustrative screening limits only; check real component datasheets.
nominal_voltage = {"Voltage Regulator": 5.0, "Power MOSFET": 12.0,
                   "Temperature Sensor": 3.3, "Signal Amplifier": 9.0}
nominal_current = {"Voltage Regulator": 0.8, "Power MOSFET": 1.6,
                   "Temperature Sensor": 0.03, "Signal Amplifier": 0.25}
v_ref = df["Component"].map(nominal_voltage)
i_ref = df["Component"].map(nominal_current)
df["Anomaly_Flag"] = ((df["Temperature_C"] > 75) |
    (df["Voltage_V"] < v_ref * 0.85) | (df["Voltage_V"] > v_ref * 1.15) |
    (df["Current_A"] > i_ref * 1.8))
print("Flagged observations:", int(df["Anomaly_Flag"].sum()))

sns.set_theme(style="whitegrid")
# Bar chart
means = df.groupby("Component")["Temperature_C"].mean()
means.plot(kind="bar", title="Average Temperature by Component", ylabel="Temperature (°C)")
plt.tight_layout(); plt.savefig("01_bar_chart_temperature.png", dpi=180); plt.show(); plt.close()
# Scatter plot
sns.scatterplot(data=df, x="Voltage_V", y="Temperature_C", hue="Component", style="Anomaly_Flag")
plt.title("Voltage vs Temperature"); plt.tight_layout()
plt.savefig("02_scatter_voltage_temperature.png", dpi=180); plt.show(); plt.close()
# Histogram
sns.histplot(data=df, x="Temperature_C", bins=20, kde=True)
plt.title("Temperature Distribution"); plt.tight_layout()
plt.savefig("03_histogram_temperature.png", dpi=180); plt.show(); plt.close()
# Correlation heatmap
sns.heatmap(df[metrics].corr(), annot=True, cmap="coolwarm", center=0, fmt=".2f")
plt.title("Correlation Heatmap"); plt.tight_layout()
plt.savefig("04_correlation_heatmap.png", dpi=180); plt.show(); plt.close()
# Temperature over time
plt.plot(df["Timestamp"], df["Temperature_C"])
plt.axhline(75, linestyle="--", label="Illustrative screening limit")
plt.title("Temperature over Time"); plt.xlabel("Time"); plt.ylabel("Temperature (°C)")
plt.legend(); plt.xticks(rotation=25); plt.tight_layout()
plt.savefig("05_temperature_over_time.png", dpi=180); plt.show(); plt.close()
