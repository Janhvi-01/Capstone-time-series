# 01_EDA (Exploratory Data Analysis)

**Purpose**: Inspect the time series, visualize seasonality/trend, and check missingness/outliers.

Suggested code cells:

```python
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('data/sample.csv', parse_dates=['date'])
df = df.set_index('date').asfreq('D')
print(df.head())
df['sales'].plot(title='Sales time series', figsize=(10,4))
plt.show()

# rolling mean/std
df['sales'].rolling(7).mean().plot(label='7d_mean')
df['sales'].rolling(30).mean().plot(label='30d_mean')
plt.legend()
plt.show()

# histogram
df['sales'].hist(bins=20)
plt.show()
