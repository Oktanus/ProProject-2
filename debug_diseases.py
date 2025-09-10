import pandas as pd

# Veri setini yükle
df = pd.read_csv('augmented_as_dataset.csv', low_memory=False)

# Hastalıkları listele
diseases = sorted(df['Disease'].unique())
print(f"Toplam hastalık sayısı: {len(diseases)}")
print("\nTÜM HASTALIKLAR:")
for i, disease in enumerate(diseases, 1):
    print(f"{i:3d}. {disease}")

# Panic disorder var mı?
panic_diseases = [d for d in diseases if 'panic' in d.lower()]
if panic_diseases:
    print(f"\n🎯 PANIC ile ilgili hastalıklar bulundu: {panic_diseases}")
else:
    print("\n❌ Panic disorder bulunamadı!")

# Anxiety ile ilgili hastalıklar?
anxiety_diseases = [d for d in diseases if 'anxiety' in d.lower()]
if anxiety_diseases:
    print(f"\n🎯 ANXIETY ile ilgili hastalıklar: {anxiety_diseases}")

# Veri setindeki ilk birkaç panic disorder kaydına bakalım
if panic_diseases:
    for panic_disease in panic_diseases:
        print(f"\n{panic_disease} için örnek veriler:")
        panic_rows = df[df['Disease'] == panic_disease].head(2)
        for idx, row in panic_rows.iterrows():
            symptoms = [row[col] for col in df.columns if col.startswith('Symptom_') and pd.notna(row[col])]
            print(f"  Semptomlar: {symptoms}")
