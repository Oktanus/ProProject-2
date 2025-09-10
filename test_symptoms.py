#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Basit test - sadece semptom eşleştirme
import sys
import os

# train_model_enhanced modülünden fonksiyonları import et
sys.path.append(os.path.dirname(__file__))
from train_model_enhanced import enhanced_symptom_matching, ENHANCED_SYMPTOM_MAPPING

def test_multiple_patient_cases():
    print("🏥 ÇOK HASTALI TEST SENARYOLARİ")
    print("=" * 80)
    
    # TEST VAKALARI
    test_cases = [
        {
            "name": "VAKA 1: Panik Atak",
            "symptoms": "Son zamanlarda çok kaygılıyım ve sürekli endişeliyim. Kalp çarpıntım var, nefes alamıyorum, göğsümde sıkışma hissi var. Bazen çok hızlı nefes alıyorum ve korku hissediyorum.",
            "expected": "Panic Disorder"
        },
        {
            "name": "VAKA 2: Migren",
            "symptoms": "Başım çok ağrıyor, özellikle tek tarafta. Işıktan rahatsız oluyorum, bulantım var. Baş dönmesi de oluyor bazen.",
            "expected": "Migraine / Tension Headache"
        },
        {
            "name": "VAKA 3: Gastroenterit",
            "symptoms": "Karnım çok ağrıyor, mide bulantım var ve kusuyorum. İshalim başladı, çok halsizim. Bazen mide yanması da oluyor.",
            "expected": "Gastroenteritis / Food Poisoning"
        }
    ]
    
    for case in test_cases:
        print(f"\n🎯 {case['name']}")
        print("-" * 60)
        print(f"📝 Şikayet: {case['symptoms']}")
        print(f"🎯 Beklenen: {case['expected']}")
        print("\n🔍 SEMPTOM ANALİZİ:")
        
        # Semptom eşleştirme
        matches = enhanced_symptom_matching(case['symptoms'])
        
        if matches:
            print(f"✅ {len(matches)} semptom tespit edildi:")
            for i, (eng_symptom, score) in enumerate(sorted(matches.items(), key=lambda x: x[1], reverse=True), 1):
                # En yaygın Türkçe karşılığını al
                turkish_variants = ENHANCED_SYMPTOM_MAPPING.get(eng_symptom, [])
                main_turkish = turkish_variants[0] if turkish_variants else "?"
                print(f"  {i:2d}. {eng_symptom} ({main_turkish}) - %{score:.0f}")
        else:
            print("❌ Hiç semptom bulunamadı!")
        
        print("\n" + "="*80)
    
    return test_cases

def analyze_symptom_coverage():
    """Semptom sözlüğümüzün kapsamını analiz et"""
    print("\n📊 SEMPTOM SÖZLÜĞÜ ANALİZİ")
    print("=" * 60)
    
    # Kategorilere ayır
    categories = {
        "Baş/Beyin": ["headache", "dizziness", "migraine", "facial_pain"],
        "Kalp/Dolaşım": ["palpitations", "chest_tightness", "chest_pain", "irregular_heartbeat"],
        "Solunum": ["shortness_of_breath", "difficulty_breathing", "cough", "wheezing"],
        "Mide/Bağırsak": ["nausea", "vomiting", "diarrhea", "stomach_bloating", "abdominal_pain"],
        "Ruh Sağlığı": ["anxiety_and_nervousness", "depression", "fears_and_phobias"],
        "Ağrı": ["muscle_pain", "joint_pain", "back_pain", "neck_pain"]
    }
    
    print(f"📚 Toplam semptom sayısı: {len(ENHANCED_SYMPTOM_MAPPING)}")
    
    for category, symptoms in categories.items():
        found_symptoms = [s for s in symptoms if s in ENHANCED_SYMPTOM_MAPPING]
        print(f"  {category:<15}: {len(found_symptoms)}/{len(symptoms)} semptom var")
    
    print(f"\n🔝 EN ÇOK TÜRKÇE KARŞILIĞI OLAN SEMPTOMLAR:")
    sorted_by_variants = sorted(ENHANCED_SYMPTOM_MAPPING.items(), 
                               key=lambda x: len(x[1]), reverse=True)
    
    for i, (eng_symptom, turkish_variants) in enumerate(sorted_by_variants[:5], 1):
        print(f"  {i}. {eng_symptom}: {len(turkish_variants)} varyant")
        print(f"     Örnekler: {turkish_variants[:3]}")

if __name__ == "__main__":
    # Önce semptom sözlüğü analizi
    analyze_symptom_coverage()
    
    # Sonra hasta vakaları testi
    test_multiple_patient_cases()
