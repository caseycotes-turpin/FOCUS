import pandas as pd
import numpy as np

print("Chargement des données brutes labellisées...")
df = pd.read_csv('dataset_global_labellise.csv')

# At 72 Hz, 72 lines = 1 second
window_size = 72 
# Overlap
step_size = 36   

features_list = []

print("Extraction in progress...")


for participant_id, group in df.groupby('Participant_ID'):
    
    group = group.sort_values(by='Temps(s)').reset_index(drop=True)
    
    # Going through data with sliding window
    for i in range(0, len(group) - window_size + 1, step_size):
        window = group.iloc[i:i + window_size]
        
        # --- FEATURE ENGINEERING ---
        # A. Speeds
        mean_vel = window['VitesseAngulaire'].mean()
        max_vel = window['VitesseAngulaire'].max()
        var_vel = window['VitesseAngulaire'].var()
        
        # B. Saccades and fixation
        fixation_ratio = (window['EtatRegard'] == 'Fixation').mean()
        saccade_ratio = (window['EtatRegard'] == 'Saccade').mean()
        
        # C. Physiology
        blink_frames = window['Clignement'].sum()
        
        # D. Spatial Dispersion
        dispersion_x = window['DirRegardX'].var()
        dispersion_y = window['DirRegardY'].var()
        dispersion_z = window['DirRegardZ'].var()
        
        # E. Window's Label
        label = window['Label'].mode()[0]
        
        # Add stats to list
        features_list.append({
            'Participant_ID': participant_id,
            'mean_velocity': mean_vel,
            'max_velocity': max_vel,
            'var_velocity': var_vel,
            'fixation_ratio': fixation_ratio,
            'saccade_ratio': saccade_ratio,
            'blink_frames': blink_frames,
            'dispersion_x': dispersion_x,
            'dispersion_y': dispersion_y,
            'dispersion_z': dispersion_z,
            'Label': label
        })


df_features = pd.DataFrame(features_list)

nom_fichier_sortie = "dataset_features_stw.csv"
df_features.to_csv(nom_fichier_sortie, index=False)

print("\nSuccess !")
print(f"New dataset created : {nom_fichier_sortie}")
print(f"Number of windows for training : {len(df_features)}")
print("\nData preview : ")
print(df_features.head())