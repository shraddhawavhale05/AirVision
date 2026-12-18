import pandas as pd
import numpy as np

# Load Dataset
df = pd.read_csv("AirVision_AQI_Dataset.csv")

# Display Basic Information
print("AIRVISION - INDIA AIR QUALITY ANALYSIS")

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# Convert Date Column
df['date'] = pd.to_datetime(df['date'])

# Convert Number of Stations
df['no_stations'] = pd.to_numeric(
    df['no_stations'], errors='coerce'
)

# Check Duplicate Records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Check Data Types
print("\nUpdated Data Types:")
print(df.dtypes)

# Statistical Summary
print("\nStatistical Summary:")
print(df.describe())

import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create output folder
os.makedirs("visualizations", exist_ok=True)

# Extract Year
df['year'] = df['date'].dt.year

# Calculate Yearly Average AQI
yearly_aqi = df.groupby('year')['aqi'].mean()

# Create Visualization
plt.figure(figsize=(12, 6))

sns.lineplot(
    x=yearly_aqi.index,
    y=yearly_aqi.values,
    marker='o',
    linewidth=2.5
)

plt.title(
    'AirVision: Year-wise Average AQI Trend',
    fontsize=16,
    fontweight='bold'
)

plt.xlabel('Year')
plt.ylabel('Average AQI')

plt.xticks(yearly_aqi.index)
plt.grid(alpha=0.3)

plt.tight_layout()

# Save Chart
plt.savefig(
    'visualizations/yearly_aqi_trend.png',
    dpi=300
)

plt.show()

# Top 10 Cities by Average AQI

city_analysis = df.groupby('city').agg(
    average_aqi=('aqi', 'mean'),
    total_records=('aqi', 'count')
)

# Filter cities with sufficient records
city_analysis = city_analysis[
    city_analysis['total_records'] >= 30
]

top_cities = city_analysis.sort_values(
    by='average_aqi',
    ascending=False
).head(10)

plt.figure(figsize=(12, 7))

sns.barplot(
    x=top_cities['average_aqi'],
    y=top_cities.index
)

plt.title(
    'AirVision: Top 10 Cities by Average AQI',
    fontsize=16,
    fontweight='bold'
)

plt.xlabel('Average AQI')
plt.ylabel('City')

plt.tight_layout()

plt.savefig(
    'visualizations/top_10_cities.png',
    dpi=300
)

plt.show()

print("\nTop 10 Cities:")
print(top_cities)

# AQI Category Distribution

category_counts = df['aqi_category'].value_counts()

plt.figure(figsize=(10, 6))

ax = sns.barplot(
    x=category_counts.index,
    y=category_counts.values
)

# Add value labels
for container in ax.containers:
    ax.bar_label(container, fmt='%.0f', padding=3)

plt.title(
    'AirVision: Distribution of AQI Categories',
    fontsize=15,
    fontweight='bold'
)

plt.xlabel('AQI Category')
plt.ylabel('Number of Records')
plt.xticks(rotation=20)

plt.tight_layout()

plt.savefig(
    'visualizations/aqi_category_distribution.png',
    dpi=300
)

plt.show()

print("\nAQI Category Distribution:")
print(category_counts)

# Top 10 Prominent Pollutants

pollutant_counts = df[
    'prominent_pollutant'
].value_counts().head(10)

plt.figure(figsize=(11, 6))

ax = sns.barplot(
    x=pollutant_counts.values,
    y=pollutant_counts.index
)

for container in ax.containers:
    ax.bar_label(container, fmt='%.0f', padding=4)

plt.title(
    'AirVision: Top 10 Prominent Pollutant Combinations',
    fontsize=15,
    fontweight='bold'
)

plt.xlabel('Number of Records')
plt.ylabel('Pollutant Combination')

plt.tight_layout()

plt.savefig(
    'visualizations/top_10_pollutants.png',
    dpi=300
)

plt.show()


# Monthly AQI Trend Analysis

df['date'] = pd.to_datetime(df['date'])

df['month'] = df['date'].dt.to_period('M')

monthly_aqi = df.groupby('month')['aqi'].mean()

plt.figure(figsize=(14, 6))
monthly_aqi.plot(kind='line', marker='o')

plt.title('AirVision: Monthly Average AQI Trend')
plt.xlabel('Month')
plt.ylabel('Average AQI')
plt.xticks(rotation=45)
plt.grid(True)

plt.tight_layout()
plt.savefig('monthly_aqi_trend.png')
plt.show()


# PROJECT INSIGHTS

print("\n========== AIRVISION PROJECT INSIGHTS ==========")

city_aqi = df.groupby('city')['aqi'].mean()

print("\nHighest AQI City:")
print(city_aqi.idxmax(), city_aqi.max())

print("\nLowest AQI City:")
print(city_aqi.idxmin(), city_aqi.min())

print("\nOverall Average AQI:")
print(df['aqi'].mean())

print("\nMost Common Pollutant:")
print(df['prominent_pollutant'].mode()[0])

df['year'] = df['date'].dt.year
year_aqi = df.groupby('year')['aqi'].mean()

print("\nYear with Highest Average AQI:")
print(year_aqi.idxmax(), year_aqi.max())

print("\nAQI Category Distribution:")
print(df['aqi_category'].value_counts())
