import pandas as pd

df = pd.read_csv('augmented_as_dataset.csv', low_memory=False)
print(f"Rows: {len(df)}, Columns: {len(df.columns)}")

# Panic disorder check
panic_count = len(df[df['Disease'] == 'panic disorder'])
print(f"Panic disorder rows: {panic_count}")

# All diseases
diseases = df['Disease'].unique()
print(f"Total diseases: {len(diseases)}")

# Show first few diseases
for i, disease in enumerate(sorted(diseases)[:10]):
    print(f"{i+1}. {disease}")

print("...")
print("Sample panic disorder:")
if panic_count > 0:
    panic_sample = df[df['Disease'] == 'panic disorder'].iloc[0]
    print(panic_sample[['Disease', 'Symptom_1', 'Symptom_2', 'Symptom_3']])
