#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hızlı Test için Basit Semptom Checker
Büyük modelin eğitilmesi beklenirken test amaçlı kullanılabilir
"""

from flask import Flask, request, jsonify, render_template
import pandas as pd
import numpy as np
import re
import json
from datetime import datetime

app = Flask(__name__)

# Basit Türkçe semptom-hastalık eşleştirme sözlüğü
SIMPLE_SYMPTOM_DISEASE_MAP = {
    # Ateş ile ilgili
    "ateş": ["Grip", "COVID-19", "Enfeksiyon", "Soğuk Algınlığı"],
    "hararet": ["Grip", "COVID-19", "Enfeksiyon"],
    
    # Baş ağrısı
    "baş ağrı": ["Migren", "Tansiyon", "Stres", "Sinüzit"],
    "başağrı": ["Migren", "Tansiyon", "Stres"],
    "migren": ["Migren"],
    
    # Öksürük
    "öksürük": ["COVID-19", "Grip", "Bronşit", "Astım", "Soğuk Algınlığı"],
    "öksür": ["COVID-19", "Grip", "Bronşit"],
    
    # Nefes darlığı
    "nefes dar": ["COVID-19", "Astım", "Kalp Hastalığı", "Anemi"],
    "nefes alma güçlüğü": ["COVID-19", "Astım", "Kalp Hastalığı"],
    "dispne": ["Astım", "Kalp Hastalığı"],
    
    # Mide problemleri
    "bulantı": ["Gastrit", "Gıda Zehirlenmesi", "Migren", "Hamilelik"],
    "mide bulantı": ["Gastrit", "Gıda Zehirlenmesi"],
    "kusma": ["Gastrit", "Gıda Zehirlenmesi", "Migren"],
    "karın ağrı": ["Gastrit", "Apandisit", "İBS", "Gıda Zehirlenmesi"],
    
    # İshal ve sindirim
    "ishal": ["Gastroenterit", "Gıda Zehirlenmesi", "İBS"],
    "diyare": ["Gastroenterit", "Gıda Zehirlenmesi"],
    
    # Yorgunluk
    "yorgun": ["Anemi", "Depresyon", "Tiroid", "COVID-19", "Grip"],
    "halsiz": ["Anemi", "Depresyon", "Tiroid"],
    "güçsüz": ["Anemi", "Kas Hastalığı"],
    
    # Baş dönmesi
    "baş dön": ["Tansiyon", "Anemi", "Vertigo", "Hipoglisemi"],
    "dönme": ["Vertigo", "Tansiyon"],
    
    # Göğüs ağrısı
    "göğüs ağrı": ["Kalp Krizi", "Anjina", "Göğüs Duvarı Ağrısı", "Reflü"],
    "chest pain": ["Kalp Krizi", "Anjina"],
    
    # Boğaz ağrısı
    "boğaz ağrı": ["Boğaz Enfeksiyonu", "Soğuk Algınlığı", "Grip"],
    "gırtlak": ["Boğaz Enfeksiyonu"],
    
    # Eklem ağrıları
    "eklem ağrı": ["Artrit", "Romatizma", "Gut"],
    "kas ağrı": ["Kas Gerginliği", "Fibromiyalji", "Grip"],
    
    # Deri problemleri
    "kaşıntı": ["Egzama", "Alerji", "Mantar Enfeksiyonu"],
    "döküntü": ["Egzama", "Alerji", "Viral Enfeksiyon"],
    "kızarık": ["Alerji", "Egzama", "Dermatit"],
    
    # Uyku problemleri
    "uykusuz": ["Anksiyete", "Depresyon", "Stres", "Uyku Apnesi"],
    "uyuyamama": ["İnsomni", "Anksiyete", "Stres"],
    
    # Psikolojik belirtiler
    "anksiye": ["Anksiyete Bozukluğu", "Panik Bozukluk"],
    "kaygı": ["Anksiyete Bozukluğu", "Depresyon"],
    "üzüntü": ["Depresyon", "Yas Süreci"],
    "depres": ["Depresyon", "Bipolar Bozukluk"],
    
    # COVID-19 spesifik
    "koku kaybı": ["COVID-19"],
    "tat kaybı": ["COVID-19"],
    "anosmia": ["COVID-19"],
    
    # Kalp ile ilgili
    "çarpıntı": ["Aritmia", "Anksiyete", "Hipertiroidi", "Kalp Hastalığı"],
    "palpitasyon": ["Aritmia", "Anksiyete"],
    
    # İdrar sistemi
    "idrar yak": ["İdrar Yolu Enfeksiyonu", "Prostat"],
    "sık idrar": ["Diyabet", "Prostat", "İYE"],
    
    # Kadın sağlığı
    "adet düzensiz": ["PKOS", "Hormonal Bozukluk", "Tiroid"],
    "pelvik ağrı": ["Jinekolojik Problem", "İYE"],
}

def analyze_symptoms_simple(text):
    """Basit semptom analizi"""
    text = text.lower()
    found_symptoms = []
    possible_diseases = []
    
    # Semptomları ara
    for symptom, diseases in SIMPLE_SYMPTOM_DISEASE_MAP.items():
        if symptom in text:
            found_symptoms.append(symptom)
            possible_diseases.extend(diseases)
    
    if not found_symptoms:
        return None
    
    # En sık geçen hastalıkları bul
    disease_count = {}
    for disease in possible_diseases:
        disease_count[disease] = disease_count.get(disease, 0) + 1
    
    # En yüksek skora sahip hastalığı seç
    if disease_count:
        top_disease = max(disease_count, key=disease_count.get)
        confidence = min(disease_count[top_disease] / len(found_symptoms), 1.0)
        
        return {
            'disease': top_disease,
            'confidence': confidence,
            'found_symptoms': found_symptoms,
            'all_possible': list(set(possible_diseases)),
            'method': 'simple_matching'
        }
    
    return None

@app.route('/')
def index():
    """Ana sayfa"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Semptom tahmini"""
    try:
        data = request.get_json()
        symptoms = data.get('symptoms', '').strip()
        
        if not symptoms:
            return jsonify({'error': 'Lütfen semptomlarınızı giriniz'}), 400
        
        # Basit analiz yap
        result = analyze_symptoms_simple(symptoms)
        
        if result:
            return jsonify({
                'disease': result['disease'],
                'confidence': result['confidence'],
                'matched_symptoms': {s: 80 for s in result['found_symptoms']},
                'method': 'simple_test',
                'note': 'Bu basit test sürümüdür. Gelişmiş model eğitimi tamamlandığında daha doğru sonuçlar alınacak.'
            })
        else:
            return jsonify({
                'error': 'Girilen semptomlarla eşleşen hastalık bulunamadı. Daha açıklayıcı semptomlar giriniz.'
            }), 400
            
    except Exception as e:
        return jsonify({'error': f'Hata oluştu: {str(e)}'}), 500

@app.route('/feedback', methods=['POST'])
def feedback():
    """Geri bildirim al"""
    try:
        data = request.get_json()
        rating = data.get('rating')
        comments = data.get('comments', '')
        
        # Basit log
        log_data = {
            'timestamp': datetime.now().isoformat(),
            'rating': rating,
            'comments': comments
        }
        
        print(f"Feedback: {log_data}")
        
        return jsonify({'message': 'Geri bildiriminiz alındı! Teşekkürler.'})
        
    except Exception as e:
        return jsonify({'error': f'Feedback hatası: {str(e)}'}), 500

@app.route('/health')
def health():
    """Sistem durumu"""
    return jsonify({
        'status': 'healthy',
        'mode': 'simple_test',
        'enhanced_nlp': False,
        'note': 'Gelişmiş model eğitimi devam ediyor'
    })

@app.route('/stats')
def stats():
    """İstatistikler"""
    return jsonify({
        'mode': 'simple_test',
        'available_symptoms': len(SIMPLE_SYMPTOM_DISEASE_MAP),
        'note': 'Test modu - gelişmiş istatistikler model tamamlandığında mevcut olacak'
    })

if __name__ == '__main__':
    print("🏥 Basit Test Modu - Semptom Checker")
    print("=" * 50)
    print("📍 Adres: http://localhost:5000")
    print("⚠️  Bu basit test sürümüdür")
    print("🤖 Gelişmiş model eğitimi arka planda devam ediyor")
    print("=" * 50)
    
    app.run(debug=True, host='0.0.0.0', port=5000)
