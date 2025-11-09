
### notebooks/02_Feature_Engineering.md
```md
# 02_Feature_Engineering

Create lag features, rolling stats, and date parts.

```python
from src.data_preprocessing import create_features
import pandas as pd

df = pd.read_csv('data/sample.csv', parse_dates=['date']).set_index('date').asfreq('D')
X = create_features(df, target_col='sales', lags=[1,7,14], windows=[7,14])
print(X.tail())
