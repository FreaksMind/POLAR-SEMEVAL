import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv('train_data_old.csv')

df_selected = df[['text', 'polarization']]

df_selected.rename(columns={'polarization': 'label'}, inplace=True)

train_df, test_df = train_test_split(df_selected, test_size=0.2, random_state=42)

train_df.to_csv('train_data.csv', index=False)
test_df.to_csv('test_data.csv', index=False)
