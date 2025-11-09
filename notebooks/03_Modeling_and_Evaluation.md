
### notebooks/03_Modeling_and_Evaluation.md
```md
# 03_Modeling_and_Evaluation

Train LightGBM and (optionally) LSTM, evaluate with RMSE/MAE/MAPE.

```python
from src.model_train import train_all
train_all(data_path='data/sample.csv', out_dir='models/')
