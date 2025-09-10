import pandas as pd

# CSV'yi yükle
df = pd.read_csv('augmented_as_dataset.csv')

# Tüm semptomları topla
symptoms = set()
for _, row in df.iterrows():
    for val in row[1:]:
        if pd.notna(val) and str(val).strip() != '' and str(val) != 'nan':
            symptoms.add(str(val))

print(f'Toplam semptom sayısı: {len(symptoms)}')
print('\nİlk 50 semptom:')
for s in sorted(list(symptoms))[:50]:
    print(f'- {s}')

print('\n"fever" veya "headache" içeren semptomlar:')
for s in sorted(symptoms):
    if 'fever' in s.lower() or 'headache' in s.lower() or 'head' in s.lower() or 'ache' in s.lower():
        print(f'- {s}')
