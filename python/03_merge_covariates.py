import pandas as pd

print("Loading files...")
df_features = pd.read_csv('dataset_features_stw.csv')
df_meta = pd.read_csv('Metadata-confouding_2eanalyse.csv')

df_features['Participant_ID'] = df_features['Participant_ID'].astype(int)
df_meta['Participant_ID'] = df_meta['Participant_ID'].astype(int)


df_final = pd.merge(df_features, df_meta, on='Participant_ID', how='left')

print("Encodage des variables catégorielles...")

# Sex : f -> 0, m -> 1
df_final['sexe'] = df_final['sexe'].map({'f': 0, 'm': 1})


df_final['Experience_VR'] = df_final['Experience_VR'].map({'n': 0, 'i': 1, 'e': 2})


if df_final.isnull().sum().sum() > 0:
    print("\nWarning : Missing values after merging")
    df_final = df_final.dropna()

nom_fichier_final = "dataset_final_ml.csv"
df_final.to_csv(nom_fichier_final, index=False)

print("\nSuccessfully Merged")
print(f"File ready for training: {nom_fichier_final}")
print("\nfinal columns :")
print(df_final.columns.tolist())