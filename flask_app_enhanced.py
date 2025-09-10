from flask import Flask, request, jsonify, render_template
import os, sys, numpy as np, pandas as pd, re
from dataclasses import dataclass, field
from uuid import uuid4
from typing import Set, Dict
import pickle
import warnings
warnings.filterwarnings('ignore')

# Enhanced model import - YENİ SEMPTOM BAZLI METOD
try:
    from train_model_enhanced import predict_disease_by_symptom_match, enhanced_symptom_matching, TurkishNLPProcessor
    ENHANCED_MODEL_AVAILABLE = True
    print("✅ Gelişmiş semptom-bazlı model yüklendi!")
except ImportError as e:
    print(f"❌ Enhanced model import hatası: {e}")
    ENHANCED_MODEL_AVAILABLE = False

# Türkçe hastalık isimleri için daha kapsamlı sözlük
_DISEASE_TR_OVERRIDES = {
    "panic disorder": "Panik bozukluk",
    "diabetes": "Diyabet", 
    "heart attack": "Kalp krizi", 
    "allergy": "Alerji",
    "jaundice": "Sarılık", 
    "drug reaction": "İlaç reaksiyonu", 
    "acne": "Akne", 
    "bronchial asthma": "Bronşiyal astım", 
    "gerd": "Gastroözofageal reflü",
    "pneumonia": "Zatürre", 
    "tuberculosis": "Tüberküloz", 
    "migraine": "Migren",
    "varicose veins": "Varis", 
    "common cold": "Soğuk algınlığı",
    "urinary tract infection": "İdrar yolu enfeksiyonu", 
    "hypertension": "Hipertansiyon",
    "fungal infection": "Mantar enfeksiyonu", 
    "chronic cholestasis": "Kronik kolestaz",
    "peptic ulcer disease": "Peptik ülser hastalığı", 
    "gastroenteritis": "Gastroenterit",
    "bronchitis": "Bronşit", 
    "cervical spondylosis": "Servikal spondiloz",
    "malaria": "Sıtma", 
    "dengue": "Dang humması", 
    "typhoid": "Tifo",
    "paralysis": "Felç", 
    "brain hemorrhage": "Beyin kanaması",
    "psoriasis": "Sedef hastalığı",
    "arthritis": "Artrit", 
    "hepatitis a": "Hepatit A", 
    "hepatitis b": "Hepatit B",
    "chicken pox": "Su çiçeği", 
    "hyperthyroidism": "Hipertiroidi", 
    "hypoglycemia": "Hipoglisemi",
    "osteoarthritis": "Osteoartrit",
    "rheumatoid arthritis": "Romatoid artrit",
    "fibromyalgia": "Fibromiyalji",
    "irritable bowel syndrome": "İrritabl bağırsak sendromu",
    "inflammatory bowel disease": "İnflamatuar bağırsak hastalığı",
    "anxiety disorder": "Anksiyete bozukluğu",
    "depression": "Depresyon",
    "bipolar disorder": "Bipolar bozukluk",
    "schizophrenia": "Şizofreni",
    "epilepsy": "Epilepsi",
    "parkinson's disease": "Parkinson hastalığı",
    "alzheimer's disease": "Alzheimer hastalığı",
    "multiple sclerosis": "Multipl skleroz",
    "stroke": "İnme",
    "angina": "Anjina",
    "coronary artery disease": "Koroner arter hastalığı",
    "atrial fibrillation": "Atriyal fibrilasyon",
    "deep vein thrombosis": "Derin ven trombozu",
    "pulmonary embolism": "Pulmoner emboli",
    "copd": "KOAH",
    "asthma": "Astım",
    "sleep apnea": "Uyku apnesi",
    "kidney stones": "Böbrek taşı",
    "kidney failure": "Böbrek yetmezliği",
    "liver cirrhosis": "Karaciğer sirozu",
    "gallstones": "Safra taşı",
    "pancreatitis": "Pankreatit",
    "appendicitis": "Apandisit",
    "hernia": "Fıtık",
    "cataracts": "Katarakt",
    "glaucoma": "Glokom",
    "macular degeneration": "Maküla dejenerasyonu",
    "hearing loss": "İşitme kaybı",
    "tinnitus": "Kulak çınlaması",
    "vertigo": "Vertigo",
    "eczema": "Egzama",
    "dermatitis": "Dermatit",
    "rosacea": "Rozasea",
    "melanoma": "Melanom",
    "basal cell carcinoma": "Bazal hücreli karsinom",
    "osteoporosis": "Osteoporoz",
    "gout": "Gut",
    "lupus": "Lupus",
    "crohn's disease": "Crohn hastalığı",
    "ulcerative colitis": "Ülseratif kolit",
    "celiac disease": "Çölyak hastalığı",
    "lactose intolerance": "Laktoz intoleransı",
    "food allergy": "Gıda alerjisi",
    "anemia": "Anemi",
    "leukemia": "Lösemi",
    "lymphoma": "Lenfoma",
    "breast cancer": "Meme kanseri",
    "lung cancer": "Akciğer kanseri",
    "colon cancer": "Kolon kanseri",
    "prostate cancer": "Prostat kanseri",
    "ovarian cancer": "Yumurtalık kanseri",
    "cervical cancer": "Rahim ağzı kanseri",
    "endometriosis": "Endometriozis",
    "polycystic ovary syndrome": "Polikistik over sendromu",
    "menopause": "Menopoz",
    "erectile dysfunction": "Erektil disfonksiyon",
    "benign prostatic hyperplasia": "Benign prostat hiperplazisi"
}

def translate_disease_to_turkish(disease_name: str) -> str:
    """Hastalık adını Türkçe'ye çevir"""
    if not disease_name:
        return ""
    
    # Önce tam eşleşme ara
    disease_lower = disease_name.lower().strip()
    if disease_lower in _DISEASE_TR_OVERRIDES:
        return _DISEASE_TR_OVERRIDES[disease_lower]
    
    # Kısmi eşleşme ara
    for en_name, tr_name in _DISEASE_TR_OVERRIDES.items():
        if en_name in disease_lower or disease_lower in en_name:
            return tr_name
    
    # Bulunamazsa orijinal adı döndür
    return disease_name.title()

@dataclass
class PredictionSession:
    session_id: str = field(default_factory=lambda: str(uuid4()))
    predictions: list = field(default_factory=list)
    feedback_count: int = 0

app = Flask(__name__)
app.config['SECRET_KEY'] = 'enhanced-turkish-nlp-symptom-checker-2025'

# Global session storage
sessions: Dict[str, PredictionSession] = {}

# Model yükleme
model_data = None
nlp_processor = None

def load_enhanced_model():
    """Gelişmiş modeli yükle"""
    global model_data, nlp_processor
    
    try:
        # Model dosyasının yolunu dinamik olarak al
        import os
        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(script_dir, 'enhanced_model.pkl')
        
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        
        if ENHANCED_MODEL_AVAILABLE:
            nlp_processor = TurkishNLPProcessor()
        
        print("Enhanced model başarıyla yüklendi")
        return True
    except FileNotFoundError:
        print("Enhanced model bulunamadı. Model eğitilmeli.")
        return False
    except Exception as e:
        print(f"Model yüklenirken hata: {e}")
        return False

def fallback_symptom_matching(user_input: str) -> dict:
    """Gelişmiş model yoksa fallback eşleştirme"""
    # Basit anahtar kelime eşleştirme
    basic_symptoms = {
        "ateş": "fever",
        "öksürük": "cough", 
        "baş ağrısı": "headache",
        "bulantı": "nausea",
        "kusma": "vomiting",
        "ishal": "diarrhea",
        "karın ağrısı": "abdominal_pain",
        "göğüs ağrısı": "chest_pain",
        "nefes darlığı": "shortness_of_breath",
        "yorgunluk": "fatigue",
        "baş dönmesi": "dizziness"
    }
    
    matches = {}
    user_lower = user_input.lower()
    
    for tr_symptom, en_symptom in basic_symptoms.items():
        if tr_symptom in user_lower:
            matches[en_symptom] = 90
    
    return matches

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        if not data or 'symptoms' not in data:
            return jsonify({'error': 'Semptom bilgisi gerekli'}), 400
        
        symptoms_text = data['symptoms'].strip()
        if not symptoms_text:
            return jsonify({'error': 'Lütfen semptomlarınızı giriniz'}), 400
        
        session_id = data.get('session_id', str(uuid4()))
        
        # Session oluştur veya mevcut olanı al
        if session_id not in sessions:
            sessions[session_id] = PredictionSession(session_id=session_id)
        
        session = sessions[session_id]
        
        # YENİ SEMPTOM BAZLI MODEL KULLAN
        if model_data and ENHANCED_MODEL_AVAILABLE:
            try:
                # Yeni semptom-bazlı tahmin metodu
                result = predict_disease_by_symptom_match(symptoms_text, model_data)
                
                if isinstance(result, dict) and 'top_diseases_by_symptoms' in result:
                    # Sadece semptom-bazlı tahminleri Türkçe'ye çevir
                    top_diseases_tr = []
                    for disease_info in result['top_diseases_by_symptoms']:
                        turkish_name = translate_disease_to_turkish(disease_info['disease'])
                        top_diseases_tr.append({
                            'disease': turkish_name,
                            'original_disease': disease_info['disease'],
                            'probability': disease_info['confidence_by_symptoms'],
                            'matched_symptom_count': disease_info.get('matched_symptom_count', 0)
                        })
                    
                    # En olası hastalığı Türkçe'ye çevir
                    recommended_disease = result.get('recommended_disease', '')
                    most_likely_turkish = translate_disease_to_turkish(recommended_disease)
                    
                    # Tespit edilen semptomları organize et
                    matched_symptoms = result.get('matched_symptoms', {})
                    symptom_list = []
                    for eng_symptom, score in sorted(matched_symptoms.items(), key=lambda x: x[1], reverse=True):
                        symptom_list.append({
                            'english': eng_symptom,
                            'score': score
                        })
                    
                    prediction_result = {
                        'method': 'symptom_based',
                        'most_likely_disease': most_likely_turkish,
                        'original_most_likely': recommended_disease,
                        'confidence': float(result.get('recommendation_confidence', 0)),
                        'top_diseases': top_diseases_tr,  # Sadece semptom-bazlı sonuçlar
                        'matched_symptoms': symptom_list,
                        'analysis': result.get('analysis', {}),
                        'input_text': symptoms_text,
                        'session_id': session_id
                    }
                    
                    session.predictions.append(prediction_result)
                    
                    return jsonify(prediction_result)
                else:
                    return jsonify({'error': str(result) if isinstance(result, str) else 'Tahmin yapılamadı'}), 400
                    
            except Exception as e:
                print(f"Enhanced model hatası: {e}")
                # Fallback kullan
                pass
        
        # Fallback method
        matches = fallback_symptom_matching(symptoms_text)
        
        if not matches:
            return jsonify({'error': 'Girilen semptomlarla eşleşme bulunamadı'}), 400
        
        # Basit tahmin
        most_likely = max(matches, key=matches.get)
        confidence = matches[most_likely] / 100.0
        
        # Basit hastalık eşleştirme
        disease_mapping = {
            'fever': 'Ateşli hastalık',
            'cough': 'Solunum yolu enfeksiyonu', 
            'headache': 'Migren',
            'nausea': 'Gastrit',
            'abdominal_pain': 'Gastroenterit'
        }
        
        predicted_disease = disease_mapping.get(most_likely, 'Belirsiz hastalık')
        
        # Fallback için de top_diseases formatında döndür
        prediction_result = {
            'most_likely_disease': predicted_disease,
            'original_most_likely': most_likely,
            'confidence': confidence,
            'top_diseases': [
                {'disease': predicted_disease, 'original_disease': most_likely, 'probability': confidence}
            ],
            'matched_symptoms': matches,
            'input_text': symptoms_text,
            'session_id': session_id,
            'method': 'fallback'
        }
        
        session.predictions.append(prediction_result)
        
        return jsonify(prediction_result)
        
    except Exception as e:
        print(f"Prediction hatası: {e}")
        return jsonify({'error': 'Tahmin sırasında hata oluştu'}), 500

@app.route('/feedback', methods=['POST'])
def feedback():
    try:
        data = request.get_json()
        session_id = data.get('session_id')
        rating = data.get('rating')
        comments = data.get('comments', '')
        
        if not session_id or session_id not in sessions:
            return jsonify({'error': 'Geçersiz session'}), 400
        
        session = sessions[session_id]
        session.feedback_count += 1
        
        # Feedback'i kaydet (gelecekte database'e kaydedilebilir)
        feedback_data = {
            'session_id': session_id,
            'rating': rating,
            'comments': comments,
            'timestamp': pd.Timestamp.now().isoformat(),
            'predictions': session.predictions[-1] if session.predictions else None
        }
        
        print(f"Feedback alındı: {feedback_data}")
        
        return jsonify({
            'message': 'Geri bildiriminiz alındı. Teşekkürler!',
            'feedback_count': session.feedback_count
        })
        
    except Exception as e:
        print(f"Feedback hatası: {e}")
        return jsonify({'error': 'Feedback kaydedilirken hata oluştu'}), 500

@app.route('/stats')
def stats():
    """Uygulama istatistikleri"""
    total_sessions = len(sessions)
    total_predictions = sum(len(s.predictions) for s in sessions.values())
    total_feedback = sum(s.feedback_count for s in sessions.values())
    
    model_status = "Enhanced Model" if model_data and ENHANCED_MODEL_AVAILABLE else "Fallback Model"
    
    return jsonify({
        'total_sessions': total_sessions,
        'total_predictions': total_predictions,
        'total_feedback': total_feedback,
        'model_status': model_status,
        'enhanced_model_available': ENHANCED_MODEL_AVAILABLE
    })

@app.route('/health')
def health():
    """Sağlık kontrolü"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model_data is not None,
        'enhanced_nlp': ENHANCED_MODEL_AVAILABLE,
        'timestamp': pd.Timestamp.now().isoformat()
    })

if __name__ == '__main__':
    print("Enhanced Turkish NLP Symptom Checker başlatılıyor...")
    print("=" * 60)
    
    # Model yüklemeye çalış
    model_loaded = load_enhanced_model()
    
    if not model_loaded:
        print("Model yüklenemedi. train_model_enhanced.py çalıştırın.")
        print("Fallback mode'da çalışacak.")
    
    print(f"Enhanced NLP: {'Aktif' if ENHANCED_MODEL_AVAILABLE else 'Pasif'}")
    print("=" * 60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)
