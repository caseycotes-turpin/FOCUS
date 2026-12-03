import pandas as pd
import numpy as np
import glob
import os

tous_les_participants = []

fichiers_csv = sorted(glob.glob("[0-9][0-9][0-9].csv"))

print(f"{len(fichiers_csv)} files found. Process starting...")

for fichier in fichiers_csv:
    print(f"-> Process : {fichier}")
    
    df = pd.read_csv(fichier)
    
    participant_id = fichier.split('.')[0]
    df['Participant_ID'] = participant_id
    
    df['Label'] = np.nan
    
    df['Score_Change'] = df['Score'].diff()
    index_points_marques = df[df['Score_Change'] > 0].index
    lignes_attention = 144 # (72 Hz * 2 secondes)
    
    for idx in index_points_marques:
        start_idx = max(0, idx - lignes_attention)
        df.loc[start_idx:idx, 'Label'] = 1
        
    condition_distraction = (df['TagObjetTouche'] == 'autre') & (df['Label'].isna())
    df.loc[condition_distraction, 'Label'] = 0
    
    df_clean = df.dropna(subset=['Label']).copy()
    df_clean = df_clean.drop(columns=['Score_Change'])
    
    tous_les_participants.append(df_clean)

df_global = pd.concat(tous_les_participants, ignore_index=True)

nom_fichier_sortie = "dataset_global_labellise.csv"
df_global.to_csv(nom_fichier_sortie, index=False)

print("\nSuccess")
print(f"Global dataset created : {nom_fichier_sortie}")
print(f"Number of lines : {len(fichiers_csv)} participants : {len(df_global)}")