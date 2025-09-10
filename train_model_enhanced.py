import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.feature_extraction.text import CountVectorizer
import re
import string
import unicodedata
import numpy as np
import sys
import pickle
import warnings
import os
warnings.filterwarnings('ignore')

# Türkçe NLP için gelişmiş kütüphaneleri import etmeye çalışalım
try:
    import stanza
    STANZA_AVAILABLE = True
    print("Stanza kütüphanesi bulundu - gelişmiş Türkçe NLP kullanılacak")
except ImportError:
    STANZA_AVAILABLE = False
    print("Stanza bulunamadı - temel NLP kullanılacak")

try:
    from TurkishNLP import detector
    TURKISH_NLP_AVAILABLE = True
    print("TurkishNLP kütüphanesi bulundu")
except ImportError:
    TURKISH_NLP_AVAILABLE = False
    print("TurkishNLP bulunamadı")

# Temel Türkçe stopwords
TR_STOPWORDS = {
    "ve", "ile", "de", "da", "mi", "mı", "mu", "mü", "gibi", "çok", "az", "bir", "bu", "şu", "o",
    "çünkü", "fakat", "ancak", "veya", "ya", "yani", "ki", "için", "sonra", "önce", "daha", "en",
    "ben", "sen", "o", "biz", "siz", "onlar", "var", "yok", "değil", "ama", "hem", "ya da", "olan",
    "iken", "ise", "eğer", "nasıl", "neden", "ne", "hangi", "kim", "nereden", "nereye", "kadar",
    "sonra", "bile", "hatta", "ayrıca", "böylece", "yine", "tekrar", "birlikte", "karşı"
}

PUNCT_TABLE = str.maketrans({p: " " for p in string.punctuation if p != "_"})

class TurkishNLPProcessor:
    def __init__(self):
        self.stanza_nlp = None
        self.turkish_detector = None
        
        # Stanza modelini initialize et
        if STANZA_AVAILABLE:
            try:
                # Türkçe modelini download et (ilk çalıştırmada)
                stanza.download('tr', verbose=False)
                self.stanza_nlp = stanza.Pipeline('tr', processors='tokenize,mwt,pos,lemma', verbose=False, use_gpu=False)
                print("Stanza Türkçe modeli başarıyla yüklendi")
            except Exception as e:
                print(f"Stanza yüklenemedi: {e}")
                self.stanza_nlp = None
        
        # TurkishNLP detector'ını initialize et
        if TURKISH_NLP_AVAILABLE:
            try:
                self.turkish_detector = detector
                print("TurkishNLP detector başarıyla yüklendi")
            except Exception as e:
                print(f"TurkishNLP yüklenemedi: {e}")
                self.turkish_detector = None

    def normalize_text(self, text: str) -> str:
        """Metni normalize et"""
        if not text:
            return ""
        
        # Küçük harfe çevir
        text = text.lower()
        
        # Türkçe karakterleri koru, sadece noktalama işaretlerini temizle
        text = text.translate(PUNCT_TABLE)
        
        # Unicode normalizasyon
        text = unicodedata.normalize("NFKC", text)
        
        # Çoklu boşlukları tek boşluğa çevir
        text = re.sub(r"\s+", " ", text).strip()
        
        return text

    def tokenize_and_lemmatize(self, text: str) -> list:
        """Metni tokenize et ve lemmatize et"""
        if not text:
            return []
        
        # Önce metni normalize et
        text = self.normalize_text(text)
        
        # Stanza kullanılabilirse lemmatization yap
        if self.stanza_nlp:
            try:
                doc = self.stanza_nlp(text)
                tokens = []
                for sent in doc.sentences:
                    for word in sent.words:
                        # Lemma varsa kullan, yoksa orijinal kelimeyi al
                        lemma = word.lemma if word.lemma else word.text
                        if len(lemma) > 1 and lemma not in TR_STOPWORDS:
                            tokens.append(lemma)
                return tokens
            except Exception as e:
                print(f"Stanza lemmatization hatası: {e}")
        
        # Fallback: basit tokenization
        tokens = [t for t in re.split(r"\s+", text) if t and len(t) > 1 and t not in TR_STOPWORDS]
        return tokens

    def detect_turkish_words(self, text: str) -> bool:
        """Metinde Türkçe kelimeler olup olmadığını tespit et"""
        if self.turkish_detector:
            try:
                return self.turkish_detector.is_turkish(text)
            except:
                pass
        
        # Basit Türkçe tespit: Türkçe karakterleri ara
        turkish_chars = set('çğıöşüÇĞIİÖŞÜ')
        return any(char in turkish_chars for char in text)

# Global NLP processor
nlp_processor = TurkishNLPProcessor()

# SEMPTOM ANLAMA MOTORUnote - Her semptom için hastalık ağırlıkları
SYMPTOM_DISEASE_WEIGHTS = {
    'anxiety_and_nervousness': {
        'Panic Disorder': 0.95,
        'Depression': 0.85,
        'Generalized Anxiety Disorder': 0.90,
        'ADHD': 0.60
    },
    'palpitations': {
        'Panic Disorder': 0.90,
        'Heart Disease': 0.85,
        'Arrhythmia': 0.95,
        'Hyperthyroidism': 0.80
    },
    'shortness_of_breath': {
        'Panic Disorder': 0.85,
        'Asthma': 0.95,
        'Heart Disease': 0.80,
        'COPD': 0.90
    },
    'chest_tightness': {
        'Panic Disorder': 0.88,
        'Heart Disease': 0.85,
        'Asthma': 0.75
    },
    'dizziness': {
        'Panic Disorder': 0.70,
        'Vertigo': 0.95,
        'Low Blood Pressure': 0.80
    },
    'headache': {
        'Migraine': 0.95,
        'Tension Headache': 0.90,
        'Depression': 0.60
    },
    'nausea': {
        'Panic Disorder': 0.65,
        'Gastroenteritis': 0.90,
        'Migraine': 0.75
    }
}

def intelligent_symptom_analysis(user_symptoms: set, detected_diseases: list) -> dict:
    """
    AKILLI SEMPTOM ANALİZİ - Model'e mantık katar
    """
    print(f"\n🧠 AKILLI SEMPTOM ANALİZİ BAŞLADI")
    
    # Her hastalık için akıllı skor hesapla
    intelligent_scores = {}
    
    for disease in detected_diseases:
        total_weight = 0
        symptom_count = 0
        
        for symptom in user_symptoms:
            if symptom in SYMPTOM_DISEASE_WEIGHTS:
                disease_weights = SYMPTOM_DISEASE_WEIGHTS[symptom]
                if disease in disease_weights:
                    weight = disease_weights[disease]
                    total_weight += weight
                    symptom_count += 1
                    print(f"  💡 {symptom} → {disease}: Ağırlık {weight}")
        
        if symptom_count > 0:
            # Ortalama ağırlık + semptom sayısı bonusu
            avg_weight = total_weight / symptom_count
            symptom_bonus = min(symptom_count * 0.1, 0.3)  # Max %30 bonus
            final_score = avg_weight + symptom_bonus
            
            intelligent_scores[disease] = {
                'avg_weight': avg_weight,
                'symptom_count': symptom_count,
                'total_weight': total_weight,
                'final_intelligent_score': final_score
            }
            
            print(f"  🎯 {disease}: Skor {final_score:.3f} ({symptom_count} semptom)")
    
    return intelligent_scores

# Gelişmiş İngilizce->Türkçe semptom eşleme sözlüğü (VERİ SETİNDEKİ 325 SEMPTOMUN TAMAMI)
ENHANCED_SYMPTOM_MAPPING = {
    # A
    "abdominal_distention": ["karın şişmesi", "karın gerginliği", "karın distansiyonu", "karın şişkin"],
    "abnormal_appearing_skin": ["anormal görünümlü cilt", "ciltte anormallik", "cildin anormal görünümü"],
    "abnormal_breathing_sounds": ["anormal nefes sesleri", "nefes verirken ses", "ral", "ronküs"],
    "abnormal_involuntary_movements": ["istemsiz hareketler", "titreme", "kas seğirmesi", "kontrolsüz hareketler", "tremor"],
    "abnormal_movement_of_eyelid": ["göz kapağında anormal hareket", "göz kapağı seğirmesi", "göz kapağı titresi"],
    "absence_of_menstruation": ["adet görmeme", "amenore", "regl olmama", "menstrüasyon yokluğu"],
    "abusing_alcohol": ["alkol kötüye kullanımı", "aşırı alkol", "alkol bağımlılığı"],
    "ache_all_over": ["her yer ağrıyor", "vücut genelinde ağrı", "tüm vücut ağrısı"],
    "acne_or_pimples": ["akne", "sivilce", "comedon", "siyah nokta"],
    "allergic_reaction": ["alerjik reaksiyon", "alerji", "alerjik tepki"],
    "ankle_pain": ["ayak bileği ağrısı", "ayak bileği ağrı", "bilek ağrısı"],
    "ankle_swelling": ["ayak bileği şişmesi", "ayak bileği ödemi", "bilek şişmesi"],
    "ankle_weakness": ["ayak bileği zayıflığı", "ayak bileği güçsüzlüğü"],
    "antisocial_behavior": ["antisosyal davranış", "sosyal dışı davranış"],
    "anxiety_and_nervousness": ["kaygı", "endişe", "sinirlilik", "gerginlik", "kaygılıyım", "endişeliyim", "kaygılı", "endişeli", "gergin", "stresli", "tedirginlik"],
    "apnea": ["apne", "nefes durması", "soluk durması"],
    "arm_lump_or_mass": ["kolda kitle", "kolda şişlik", "kol kitlesi"],
    "arm_pain": ["kol ağrısı", "kol ağrı", "kolum ağrıyor"],
    "arm_stiffness_or_tightness": ["kol sertliği", "kol kasılması", "kol gerginliği"],
    "arm_swelling": ["kol şişmesi", "kol ödemi"],
    "arm_weakness": ["kol zayıflığı", "kol güçsüzlüğü"],

    # B
    "back_cramps_or_spasms": ["sırt krampları", "sırt spazmları", "bel krampları"],
    "back_mass_or_lump": ["sırtta kitle", "belde kitle", "sırt kitlesi"],
    "back_pain": ["bel ağrısı", "sırt ağrısı", "belim ağrıyor", "sırtım ağrıyor"],
    "back_stiffness_or_tightness": ["sırt sertliği", "bel sertliği", "sırt kasılması"],
    "back_weakness": ["sırt zayıflığı", "bel zayıflığı"],
    "bedwetting": ["yatakta işeme", "gece işeme", "enürezis"],
    "bladder_mass": ["mesane kitlesi", "mesanede kitle"],
    "bleeding_from_ear": ["kulaktan kanama", "kulak kanaması"],
    "bleeding_from_eye": ["gözden kanama", "göz kanaması"],
    "bleeding_gums": ["diş eti kanaması", "diş etinde kanama"],
    "bleeding_or_discharge_from_nipple": ["meme başından kanama", "meme başı akıntısı"],
    "blindness": ["körlük", "görme kaybı", "görememe"],
    "blood_clots_during_menstrual_periods": ["adet döneminde pıhtı", "reglde pıhtı"],
    "blood_in_stool": ["dışkıda kan", "kanlı dışkı", "gaita da kan"],
    "blood_in_urine": ["idrarda kan", "kanlı idrar", "hematüri"],
    "bones_are_painful": ["kemik ağrısı", "kemikler ağrıyor"],
    "bowlegged_or_knock_kneed": ["bacak deformitesi", "çarpık bacak"],
    "breathing_fast": ["hızlı nefes alma", "hızlı soluma", "takipne", "hızlı nefes"],
    "bumps_on_penis": ["peniste çıkıntı", "penis üzerinde kabartı"],
    "burning_abdominal_pain": ["yanıcı karın ağrısı", "karında yanma", "yakıcı karın ağrısı"],
    "burning_chest_pain": ["yanıcı göğüs ağrısı", "göğüste yanma", "yakıcı göğüs ağrısı"],

    # C
    "changes_in_stool_appearance": ["dışkı görünümünde değişiklik", "gaita rengi değişimi"],
    "chest_tightness": ["göğüste sıkışma", "göğüs sıkışması", "göğsümde sıkışma", "göğüs baskısı", "göğüs darlaması"],
    "chills": ["titreme", "ürperme", "titriyorum", "üşüme nöbeti"],
    "cloudy_eye": ["bulanık göz", "göz bulanıklığı"],
    "congestion_in_chest": ["göğüste tıkanıklık", "göğüs konjesyonu"],
    "constipation": ["kabızlık", "konstipasyon", "dışkı yapamama", "tuvalete çıkamama"],
    "coryza": ["nezle", "burun akıntısı", "soğuk algınlığı"],
    "cough": ["öksürük", "öksür", "öksürüyorum", "öksürme"],
    "coughing_up_sputum": ["balgam çıkarma", "balgamlı öksürük"],
    "cramps_and_spasms": ["kramplar", "spazmlar", "kas kasılması"],
    "cross_eyed": ["şaşılık", "strabismus", "göz kayması"],

    # D
    "decreased_appetite": ["iştah azalması", "iştahsızlık", "yemek istememe"],
    "decreased_heart_rate": ["kalp atışında azalma", "bradikardi", "yavaş nabız"],
    "delusions_or_hallucinations": ["sanrılar", "halüsinasyonlar", "görme yanılsamaları"],
    "depression": ["depresyon", "üzüntü", "kederlilik", "mutsuzluk", "depresif", "üzgün"],
    "depressive_or_psychotic_symptoms": ["depresif belirtiler", "psikotik belirtiler", "korku", "korku hissi", "gerçeklikten kopma"],
    "diaper_rash": ["bez döküntüsü", "pişik"],
    "diarrhea": ["ishal", "diyare", "sulu dışkı", "sık dışkı"],
    "difficulty_breathing": ["nefes alma güçlüğü", "soluk alma zorluğu", "dispne"],
    "difficulty_eating": ["yemek yeme güçlüğü", "yutma zorluğu"],
    "difficulty_in_swallowing": ["yutma güçlüğü", "disfaji", "yutkunamama"],
    "difficulty_speaking": ["konuşma güçlüğü", "disfazi", "konuşamama"],
    "diminished_hearing": ["işitme azalması", "duyma zorluğu"],
    "diminished_vision": ["görme azalması", "görme bozukluğu"],
    "disturbance_of_memory": ["hafıza bozukluğu", "unutkanlık", "hafıza problemi"],
    "dizziness": ["baş dönmesi", "dönme hissi", "vertigo", "sersemlik"],
    "double_vision": ["çift görme", "diplopi", "iki görme"],
    "drainage_in_throat": ["boğazda akıntı", "boğaz akıntısı"],
    "drug_abuse": ["uyuşturucu kötüye kullanımı", "madde bağımlılığı"],
    "dry_lips": ["kuru dudaklar", "dudak kuruluğu"],
    "dry_or_flaky_scalp": ["kuru saç derisi", "pul pul saç derisi"],

    # E
    "ear_pain": ["kulak ağrısı", "kulak ağrı", "kulağım ağrıyor", "otalji"],
    "early_or_late_onset_of_menopause": ["erken veya geç menopoz", "menopoz bozukluğu"],
    "elbow_pain": ["dirsek ağrısı", "dirsek ağrı"],
    "elbow_swelling": ["dirsek şişmesi", "dirsek ödemi"],
    "elbow_weakness": ["dirsek zayıflığı", "dirsek güçsüzlüğü"],
    "emotional_symptoms": ["duygusal belirtiler", "ruhsal belirtiler"],
    "excessive_anger": ["aşırı öfke", "kontrol edilemeyen öfke"],
    "excessive_appetite": ["aşırı iştah", "çok yemek yeme", "hiperfaji"],
    "excessive_growth": ["aşırı büyüme", "gigantizm"],
    "excessive_urination_at_night": ["gece sık idrar", "nokturi"],
    "eye_burns_or_stings": ["göz yanması", "göz batması"],
    "eye_deviation": ["göz kayması", "göz sapması"],
    "eye_moves_abnormally": ["göz anormal hareketi", "göz hareket bozukluğu"],
    "eye_redness": ["göz kızarıklığı", "göz kızarması"],
    "eyelid_lesion_or_rash": ["göz kapağında lezyon", "göz kapağı döküntüsü"],
    "eyelid_swelling": ["göz kapağı şişmesi", "göz kapağı ödemi"],

    # F
    "facial_pain": ["yüz ağrısı", "yüzde ağrı", "fasiyal ağrı"],
    "fainting": ["bayılma", "senkop", "bilinç kaybı"],
    "fatigue": ["yorgunluk", "halsizlik", "güçsüzlük", "yorgun", "bitkin"],
    "fears_and_phobias": ["korkular", "fobiler", "korku nöbeti"],
    "feeling_cold": ["üşüme", "soğuk hissetme", "üşüyorum"],
    "feeling_hot": ["sıcak hissetme", "ateş basması", "sıcaklık hissi"],
    "feeling_ill": ["hasta hissetme", "kendini kötü hissetme", "rahatsızlık"],
    "fever": ["ateş", "hararet", "ateşim var", "ateşli", "pireksiya"],
    "flatulence": ["gaz çıkarma", "rüzgar", "meteorismus"],
    "flu_like_syndrome": ["grip benzeri belirtiler", "grip", "influenza"],
    "fluid_in_ear": ["kulakta sıvı", "kulak efüzyonu"],
    "fluid_retention": ["sıvı tutulumu", "ödem", "su tutma"],
    "flushing": ["kızarma", "yanak kızarması", "yüz kızarması"],
    "focal_weakness": ["odaksal zayıflık", "lokalize güçsüzlük"],
    "foot_or_toe_lump_or_mass": ["ayakta kitle", "ayak parmağında kitle"],
    "foot_or_toe_pain": ["ayak ağrısı", "ayak parmağı ağrısı"],
    "foot_or_toe_stiffness_or_tightness": ["ayak sertliği", "ayak parmağı sertliği"],
    "foot_or_toe_swelling": ["ayak şişmesi", "ayak parmağı şişmesi"],
    "foot_or_toe_weakness": ["ayak zayıflığı", "ayak parmağı zayıflığı"],
    "foreign_body_sensation_in_eye": ["gözde yabancı cisim hissi", "gözde batma"],
    "frequent_menstruation": ["sık adet görme", "sık menstrüasyon"],
    "frequent_urination": ["sık idrar yapma", "poliüri", "sık idrara çıkma"],
    "frontal_headache": ["alın ağrısı", "ön baş ağrısı", "frontal baş ağrısı"],

    # G-H
    "groin_mass": ["kasıkta kitle", "kasık kitlesi"],
    "groin_pain": ["kasık ağrısı", "inguinal ağrı"],
    "gum_pain": ["diş eti ağrısı", "dişeti ağrısı"],
    "hand_or_finger_cramps_or_spasms": ["el krampları", "parmak krampları"],
    "hand_or_finger_lump_or_mass": ["elde kitle", "parmakta kitle"],
    "hand_or_finger_pain": ["el ağrısı", "parmak ağrısı"],
    "hand_or_finger_stiffness_or_tightness": ["el sertliği", "parmak sertliği"],
    "hand_or_finger_swelling": ["el şişmesi", "parmak şişmesi"],
    "hand_or_finger_weakness": ["el zayıflığı", "parmak zayıflığı"],
    "headache": ["baş ağrısı", "baş ağrı", "başağrı", "başım ağrıyor", "sefalji"],
    "heartburn": ["mide yanması", "reflü", "içim yanıyor", "asit reflü"],
    "heavy_menstrual_flow": ["aşırı adet kanaması", "menoraji"],
    "hemoptysis": ["kan tükürme", "kanlı balgam"],
    "hesitancy": ["tereddüt", "kararsızlık"],
    "hip_pain": ["kalça ağrısı", "kalça ağrı"],
    "hip_stiffness_or_tightness": ["kalça sertliği", "kalça kasılması"],
    "hoarse_voice": ["ses kısıklığı", "boğuk ses"],
    "hostile_behavior": ["düşmanca davranış", "agresif davranış"],
    "hot_flashes": ["sıcak basması", "ani sıcaklık", "ter basması"],
    "hurts_to_breath": ["nefes alırken ağrı", "solurken ağrı"],
    "hysterical_behavior": ["histerik davranış", "aşırı duygusal tepki"],

    # I-J
    "impotence": ["iktidarsızlık", "erektil disfonksiyon"],
    "incontinence_of_stool": ["dışkı inkontinansı", "dışkı tutamama"],
    "increased_heart_rate": ["kalp atışında artış", "taşikardi", "hızlı nabız"],
    "infant_feeding_problem": ["bebek beslenme problemi", "emme zorluğu"],
    "infant_spitting_up": ["bebek kusması", "regürjitasyon"],
    "infertility": ["kısırlık", "infertilite", "çocuk sahibi olamama"],
    "insomnia": ["uykusuzluk", "uyuyamama", "uyku sorunu", "gece uyuyamıyorum"],
    "intermenstrual_bleeding": ["adet arası kanama", "spotting"],
    "involuntary_urination": ["istemsiz idrar yapma", "idrar inkontinansı"],
    "irregular_appearing_nails": ["anormal tırnak görünümü", "tırnak deformitesi"],
    "irregular_appearing_scalp": ["anormal saç derisi", "saç derisi bozukluğu"],
    "irregular_belly_button": ["göbek deformitesi", "göbek anormalliği"],
    "irregular_heartbeat": ["düzensiz kalp atışı", "aritmi", "kalp ritmi bozukluğu"],
    "irritable_infant": ["huysuz bebek", "ağlamaklı bebek"],
    "itchiness_of_eye": ["göz kaşıntısı", "göz kaşınması"],
    "itching_of_scrotum": ["skrotum kaşıntısı", "testis torbası kaşıntısı"],
    "itching_of_skin": ["cilt kaşıntısı", "deri kaşıntısı", "kaşıntı"],
    "itching_of_the_anus": ["anüs kaşıntısı", "makat kaşıntısı"],
    "itchy_ear_s": ["kulak kaşıntısı", "kulak kaşınması"],
    "itchy_eyelid": ["göz kapağı kaşıntısı"],
    "itchy_scalp": ["saç derisi kaşıntısı", "kafa derisi kaşıntısı"],
    "jaundice": ["sarılık", "ikter", "sarı renk"],
    "jaw_swelling": ["çene şişmesi", "çene ödemi"],
    "joint_pain": ["eklem ağrısı", "eklem ağrı", "eklemler ağrıyor", "artralji"],
    "joint_swelling": ["eklem şişmesi", "eklem ödemi"],

    # K-L
    "kidney_mass": ["böbrekte kitle", "böbrek kitlesi"],
    "knee_lump_or_mass": ["dizde kitle", "diz kitlesi"],
    "knee_pain": ["diz ağrısı", "diz ağrı", "dizim ağrıyor"],
    "knee_stiffness_or_tightness": ["diz sertliği", "diz kasılması"],
    "knee_swelling": ["diz şişmesi", "diz ödemi"],
    "knee_weakness": ["diz zayıflığı", "diz güçsüzlüğü"],
    "lack_of_growth": ["büyüme geriliği", "gelişme geriliği"],
    "lacrimation": ["gözyaşı akması", "aşırı gözyaşı"],
    "leg_cramps_or_spasms": ["bacak krampları", "bacak spazmları"],
    "leg_lump_or_mass": ["bacakta kitle", "bacak kitlesi"],
    "leg_pain": ["bacak ağrısı", "bacak ağrı", "bacağım ağrıyor"],
    "leg_stiffness_or_tightness": ["bacak sertliği", "bacak kasılması"],
    "leg_swelling": ["bacak şişmesi", "bacak ödemi"],
    "leg_weakness": ["bacak zayıflığı", "bacak güçsüzlüğü"],
    "lip_sore": ["dudak yarası", "dudakta yara"],
    "lip_swelling": ["dudak şişmesi", "dudak ödemi"],
    "long_menstrual_periods": ["uzun adet dönemleri", "menoraji"],
    "loss_of_sensation": ["his kaybı", "duyusal kayıp"],
    "loss_of_sex_drive": ["cinsel istek kaybı", "libido kaybı"],
    "low_back_cramps_or_spasms": ["alt bel krampları", "lomber spazm"],
    "low_back_pain": ["alt bel ağrısı", "lomber ağrı"],
    "low_back_weakness": ["alt bel zayıflığı", "lomber zayıflık"],
    "low_self_esteem": ["düşük öz güven", "özgüven eksikliği"],
    "low_urine_output": ["az idrar çıkışı", "oligüri"],
    "lower_abdominal_pain": ["alt karın ağrısı", "suprapubik ağrı"],
    "lower_body_pain": ["alt vücut ağrısı", "pelvik ağrı"],
    "lump_in_throat": ["boğazda yutkunma", "globus hissi"],
    "lump_or_mass_of_breast": ["memede kitle", "meme kitlesi"],
    "lymphedema": ["lenf ödemi", "lenf şişmesi"],

    # M-N
    "mass_in_scrotum": ["skrotumda kitle", "testis torbasında kitle"],
    "mass_on_eyelid": ["göz kapağında kitle"],
    "mass_or_swelling_around_the_anus": ["anüs çevresinde kitle", "makat çevresinde şişlik"],
    "melena": ["kanlı dışkı", "siyah dışkı"],
    "mouth_dryness": ["ağız kuruluğu", "kserostomi"],
    "mouth_pain": ["ağız ağrısı", "ağızda ağrı"],
    "mouth_ulcer": ["ağız yarası", "aftöz stomatit"],
    "muscle_cramps_contractures_or_spasms": ["kas krampları", "kas spazmları", "kas kasılması"],
    "muscle_pain": ["kas ağrısı", "kas ağrı", "miyalji", "kaslar ağrıyor"],
    "muscle_stiffness_or_tightness": ["kas sertliği", "kas gerginliği"],
    "muscle_swelling": ["kas şişmesi", "kas ödemi"],
    "muscle_weakness": ["kas zayıflığı", "kas güçsüzlüğü"],
    "nasal_congestion": ["burun tıkanıklığı", "nazal konjesyon"],
    "nausea": ["mide bulantısı", "bulantı", "mide bulanması", "bulantım var"],
    "neck_cramps_or_spasms": ["boyun krampları", "boyun spazmları"],
    "neck_mass": ["boyunda kitle", "boyun kitlesi"],
    "neck_pain": ["boyun ağrısı", "boyun ağrı", "boynum ağrıyor", "servikal ağrı"],
    "neck_stiffness_or_tightness": ["boyun sertliği", "boyun kasılması"],
    "neck_swelling": ["boyun şişmesi", "boyun ödemi"],
    "nightmares": ["kabuslar", "kötü rüyalar"],
    "nosebleed": ["burun kanaması", "epistaksis"],

    # O-P
    "obsessions_and_compulsions": ["obsesyonlar", "kompulsiyonlar", "takıntılar"],
    "pain_during_intercourse": ["cinsel ilişki sırasında ağrı", "disparuni"],
    "pain_during_pregnancy": ["hamilelik sırasında ağrı", "gebelik ağrısı"],
    "pain_in_eye": ["göz ağrısı", "göz ağrı", "gözde ağrı"],
    "pain_in_gums": ["diş eti ağrısı", "dişetinde ağrı"],
    "pain_in_testicles": ["testis ağrısı", "haya ağrısı"],
    "pain_of_the_anus": ["anüs ağrısı", "makat ağrısı"],
    "pain_or_soreness_of_breast": ["meme ağrısı", "memede hassasiyet"],
    "painful_menstruation": ["ağrılı adet", "dismenore"],
    "painful_sinuses": ["sinüs ağrısı", "sinüzit ağrısı"],
    "painful_urination": ["ağrılı idrar yapma", "dizüri"],
    "palpitations": ["kalp çarpıntısı", "çarpıntı", "kalp çarpıntım", "kalp çarpıyor"],
    "paresthesia": ["parestezi", "karıncalanma", "uyuşma"],
    "pelvic_pain": ["pelvik ağrı", "kasık ağrısı", "pelvis ağrısı"],
    "pelvic_pressure": ["pelvik baskı", "kasık baskısı"],
    "penile_discharge": ["penis akıntısı", "penis sekresyonu"],
    "penis_pain": ["penis ağrısı", "penis ağrı"],
    "penis_redness": ["penis kızarıklığı", "penis kızarması"],
    "peripheral_edema": ["periferik ödem", "bacak ödemi", "el ayak şişmesi"],
    "plugged_feeling_in_ear": ["kulakta tıkanma hissi", "kulak dolması"],
    "poor_circulation": ["zayıf dolaşım", "kan dolaşımı bozukluğu"],
    "postpartum_problems_of_the_breast": ["doğum sonrası meme problemleri"],
    "premature_ejaculation": ["erken boşalma", "prematür ejakülasyon"],
    "premenstrual_tension_or_irritability": ["adet öncesi gerginlik", "PMS"],
    "problems_during_pregnancy": ["hamilelik problemleri", "gebelik sorunları"],
    "problems_with_movement": ["hareket problemleri", "motor bozukluk"],
    "problems_with_shape_or_size_of_breast": ["meme şekli/boyutu problemleri"],
    "pulling_at_ears": ["kulak çekme", "kulağı çekme"],
    "pus_draining_from_ear": ["kulaktan irin akması", "kulak irin akıntısı"],

    # R-S
    "recent_pregnancy": ["yakın zamanda hamilelik", "yeni doğum"],
    "recent_weight_loss": ["yakın zamanda kilo kaybı", "son dönemde zayıflama"],
    "rectal_bleeding": ["rektal kanama", "makattan kanama"],
    "redness_in_ear": ["kulakta kızarıklık", "kulak kızarması"],
    "redness_in_or_around_nose": ["burun kızarıklığı", "burun çevresinde kızarıklık"],
    "regurgitation": ["regürjitasyon", "geri çıkarma"],
    "regurgitation_1": ["regürjitasyon", "kusma"],
    "restlessness": ["huzursuzluk", "rahat duramama"],
    "retention_of_urine": ["idrar tutulumu", "idrar retansiyonu"],
    "rib_pain": ["kaburga ağrısı", "göğüs kafesi ağrısı"],
    "ringing_in_ear": ["kulak çınlaması", "tinnitus", "kulağım çınlıyor"],
    "scanty_menstrual_flow": ["az adet kanaması", "oligomenore"],
    "seizures": ["nöbet", "epilepsi", "sara nöbeti"],
    "sharp_abdominal_pain": ["keskin karın ağrısı", "bıçak saplanır gibi ağrı"],
    "sharp_chest_pain": ["keskin göğüs ağrısı", "göğüste saplanma"],
    "shortness_of_breath": ["nefes darlığı", "nefes alma güçlüğü", "dispne", "nefes alamama", "nefes alamıyorum"],
    "shoulder_lump_or_mass": ["omuzda kitle", "omuz kitlesi"],
    "shoulder_pain": ["omuz ağrısı", "omuz ağrı", "omzum ağrıyor"],
    "shoulder_stiffness_or_tightness": ["omuz sertliği", "omuz kasılması"],
    "shoulder_swelling": ["omuz şişmesi", "omuz ödemi"],
    "shoulder_weakness": ["omuz zayıflığı", "omuz güçsüzlüğü"],
    "side_pain": ["yan ağrı", "böğür ağrısı", "yanım ağrıyor"],
    "sinus_congestion": ["sinüs tıkanıklığı", "sinüzit"],
    "skin_dryness_peeling_scaliness_or_roughness": ["cilt kuruluğu", "deri soyulması", "pul pul deri"],
    "skin_growth": ["cilt büyümesi", "deri çıkıntısı"],
    "skin_irritation": ["cilt tahrişi", "deri irritasyonu"],
    "skin_lesion": ["cilt lezyonu", "deri lezyonu"],
    "skin_moles": ["ben", "nevus", "cilt beni"],
    "skin_on_arm_or_hand_looks_infected": ["kol/el derisinde enfeksiyon", "kol derisinde kızarıklık"],
    "skin_on_leg_or_foot_looks_infected": ["bacak/ayak derisinde enfeksiyon", "bacak derisinde kızarıklık"],
    "skin_pain": ["cilt ağrısı", "deri ağrısı"],
    "skin_rash": ["deri döküntüsü", "döküntü", "cilt döküntüsü", "kızarıklık"],
    "skin_swelling": ["cilt şişmesi", "deri ödemi"],
    "sleepiness": ["uykulu olma", "aşırı uyku hali", "somnolans"],
    "slurring_words": ["peltek konuşma", "konuşma bozukluğu"],
    "smoking_problems": ["sigara problemleri", "sigara bağımlılığı"],
    "sneezing": ["hapşırık", "hapşırma", "hapşırıyorum"],
    "sore_in_nose": ["burun yarası", "burun içinde yara"],
    "sore_throat": ["boğaz ağrısı", "boğaz ağrı", "boğazım ağrıyor"],
    "spots_or_clouds_in_vision": ["görmede lekeler", "görme bulanıklığı"],
    "spotting_or_bleeding_during_pregnancy": ["hamilelikte kanama", "gebelikte lekelenme"],
    "stiffness_all_over": ["tüm vücutta sertlik", "yaygın sertlik"],
    "stomach_bloating": ["mide şişkinliği", "karın şişmesi"],
    "suprapubic_pain": ["suprapubik ağrı", "kasık üstü ağrı"],
    "sweating": ["terleme", "aşırı terleme", "ter", "diaforez"],
    "swelling_of_scrotum": ["skrotum şişmesi", "testis torbası şişmesi"],
    "swollen_abdomen": ["şişmiş karın", "karın distansiyonu"],
    "swollen_eye": ["şişmiş göz", "göz ödemi"],
    "swollen_lymph_nodes": ["şişmiş lenf düğümleri", "lenf bezi şişmesi"],
    "swollen_or_red_tonsils": ["şişmiş bademcikler", "tonsillit"],
    "symptoms_of_bladder": ["mesane belirtileri", "mesane sorunları"],
    "symptoms_of_eye": ["göz belirtileri", "göz sorunları"],
    "symptoms_of_infants": ["bebek belirtileri", "infantil semptomlar"],
    "symptoms_of_prostate": ["prostat belirtileri", "prostat sorunları"],
    "symptoms_of_the_face": ["yüz belirtileri", "fasiyal semptomlar"],
    "symptoms_of_the_kidneys": ["böbrek belirtileri", "böbrek sorunları"],
    "symptoms_of_the_scrotum_and_testes": ["skrotum ve testis belirtileri"],

    # T-V
    "temper_problems": ["öfke problemleri", "sinir kontrol sorunu"],
    "thirst": ["susuzluk", "aşırı susama", "polidipsi"],
    "throat_feels_tight": ["boğaz sıkışması", "boğazda daralma"],
    "throat_redness": ["boğaz kızarıklığı", "boğaz kızarması"],
    "throat_swelling": ["boğaz şişmesi", "boğaz ödemi"],
    "tongue_lesions": ["dil lezyonları", "dilde yara"],
    "too_little_hair": ["az saç", "saç dökülmesi", "kellik"],
    "toothache": ["diş ağrısı", "diş ağrı", "dişim ağrıyor"],
    "unpredictable_menstruation": ["düzensiz adet", "adet düzensizliği"],
    "unusual_color_or_odor_to_urine": ["idrar rengi/kokusu değişikliği"],
    "unwanted_hair": ["istenmeyen kıl", "aşırı kıllanma", "hirsutizm"],
    "upper_abdominal_pain": ["üst karın ağrısı", "epigastrik ağrı"],
    "uterine_contractions": ["rahim kasılmaları", "uterin kontraksiyon"],
    "vaginal_bleeding_after_menopause": ["menopoz sonrası vajinal kanama"],
    "vaginal_discharge": ["vajinal akıntı", "beyaz akıntı"],
    "vaginal_dryness": ["vajinal kuruluk", "vajina kuruluğu"],
    "vaginal_itching": ["vajinal kaşıntı", "vajina kaşıntısı"],
    "vaginal_pain": ["vajinal ağrı", "vajina ağrısı"],
    "vaginal_redness": ["vajinal kızarıklık", "vajina kızarması"],
    "vomiting": ["kusma", "kus", "kusmuk", "kusuyorum"],
    "vomiting_blood": ["kan kusma", "hematemez"],
    "vulvar_irritation": ["vulvar tahriş", "vulva tahrişi"],
    "vulvar_sore": ["vulvar yara", "vulvada yara"],

    # W
    "warts": ["siğil", "verruca"],
    "weakness": ["zayıflık", "güçsüzlük", "halsizlik", "zayıf"],
    "weight_gain": ["kilo alımı", "kilo alma", "şişmanlama"],
    "wheezing": ["hırıltı", "nefes verirken ses", "wheeze"],
    "white_discharge_from_eye": ["gözden beyaz akıntı", "göz sekresyonu"],
    "wrinkles_on_skin": ["ciltte kırışıklık", "deride kırışıklık"],
    "wrist_lump_or_mass": ["el bileğinde kitle", "bilekte kitle"],
    "wrist_pain": ["el bileği ağrısı", "bilek ağrısı"],
    "wrist_stiffness_or_tightness": ["el bileği sertliği", "bilek sertliği"],
    "wrist_swelling": ["el bileği şişmesi", "bilek şişmesi"],
    "wrist_weakness": ["el bileği zayıflığı", "bilek zayıflığı"],
}

def simple_tokenizer(text):
    """Basit tokenizer fonksiyonu - pickle edilebilir"""
    return text.split()

def enhanced_symptom_matching(user_input: str, symptom_columns: list = None) -> dict:
    """
    Gelişmiş Türkçe->İngilizce semptom eşleştirme fonksiyonu
    325 adet semptom ile tam uyumlu eşleştirme yapar
    """
    print(f"\n🔍 DEBUG: Gelen Türkçe metin: '{user_input}'")
    
    # Metni küçük harfe çevir ve temizle
    text = user_input.lower().strip()
    print(f"📝 Temizlenmiş metin: '{text}'")
    
    # NLP ile analiz
    processed_tokens = nlp_processor.tokenize_and_lemmatize(text)
    print(f"🧠 NLP tokens: {processed_tokens}")
    
    # Basit tokenizasyon (fallback)
    simple_words = text.split()
    all_words = list(set(processed_tokens + simple_words))
    print(f"🔤 Tüm kelimeler: {all_words}")
    
    # Eşleşen semptomları bul
    matches = {}
    
    print(f"\n🎯 Semptom eşleştirme analizi:")
    print(f"📊 Toplam semptom türü sayısı: {len(ENHANCED_SYMPTOM_MAPPING)}")
    
    eşleşme_sayısı = 0
    for eng_symptom, turkish_variants in ENHANCED_SYMPTOM_MAPPING.items():
        found_matches = []
        max_score = 0
        
        # Her Türkçe varyant için kontrol et
        for variant in turkish_variants:
            score = 0
            
            # 1. Tam kelime eşleşmesi (en yüksek skor)
            if variant in text:
                score = 100
                found_matches.append(f"'{variant}' (tam)")
            # 2. Kelime bazlı eşleşme
            elif variant.split():
                variant_words = variant.split()
                matching_words = [w for w in variant_words if w in all_words]
                if len(matching_words) == len(variant_words) and len(variant_words) > 0:
                    score = 90
                    found_matches.append(f"'{variant}' (kelime)")
                elif len(matching_words) > 0:
                    score = 70 * (len(matching_words) / len(variant_words))
                    if score > 50:
                        found_matches.append(f"'{variant}' (kısmi: {len(matching_words)}/{len(variant_words)})")
            
            max_score = max(max_score, score)
        
        # Eşleşme bulunursa kaydet
        if max_score > 60:  # Minimum threshold
            matches[eng_symptom] = max_score
            eşleşme_sayısı += 1
            print(f"  ✅ {eng_symptom} → {found_matches} (Score: {max_score:.1f})")
    
    print(f"\n📈 SONUÇ: {eşleşme_sayısı} semptom eşleşmesi bulundu")
    print(f"🎯 Eşleşen semptomlar: {list(matches.keys())}")
    
    return matches

def train_enhanced_model():
    """Gelişmiş model eğitimi"""
    print("Gelişmiş Türkçe NLP ile model eğitimi başlatılıyor...")
    
    # Betiğin bulunduğu dizinin mutlak yolunu al
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(script_dir, "augmented_as_dataset.csv")
    model_path = os.path.join(script_dir, 'enhanced_model.pkl')

    # Veriyi yükle
    try:
        df = pd.read_csv(dataset_path)
        print(f"Dataset yüklendi: {len(df)} satır, {len(df.columns)} sütun")
    except Exception as e:
        print(f"Dataset yüklenemedi: {e}")
        return None
    
    # Veriyi hazırla - BINARY VECTOR APPROACH (ProProject tarzı)
    symptom_columns = [col for col in df.columns if col.startswith('Symptom_')]
    y = df['Disease']
    
    print(f"Semptom sütunları ({len(symptom_columns)}): {symptom_columns}")
    
    # Tüm unique semptomları çıkar
    all_symptoms = set()
    for col in symptom_columns:
        unique_symptoms = df[col].dropna().unique()
        all_symptoms.update(unique_symptoms)
    all_symptoms = sorted(list(all_symptoms))
    
    print(f"Toplam unique semptom sayısı: {len(all_symptoms)}")
    print(f"Örnek semptomlar: {all_symptoms[:10]}")
    
    # HASTALIK DAĞILIMI ANALİZİ - Overfitting tespiti için
    disease_counts = y.value_counts()
    print(f"\n📊 HASTALIK DAĞILIMI ANALİZİ:")
    print(f"   - Toplam hastalık türü: {len(disease_counts)}")
    print(f"   - En sık hastalık: {disease_counts.iloc[0]} vaka")
    print(f"   - En nadir hastalık: {disease_counts.iloc[-1]} vaka")
    print(f"   - Ortalama vaka sayısı: {disease_counts.mean():.1f}")
    
    print(f"\n🔝 EN SIK 10 HASTALIK:")
    for i, (disease, count) in enumerate(disease_counts.head(10).items(), 1):
        percentage = (count / len(df)) * 100
        print(f"  {i:2d}. {disease:<30} - {count:5d} vaka (%{percentage:.1f})")
    
    print(f"\n⚠️ EN NADİR 10 HASTALIK:")
    for i, (disease, count) in enumerate(disease_counts.tail(10).items(), 1):
        percentage = (count / len(df)) * 100
        print(f"  {i:2d}. {disease:<30} - {count:5d} vaka (%{percentage:.1f})")
    
    # UYARI: Az örnekli hastalıklar için
    rare_diseases = disease_counts[disease_counts < 100].index.tolist()
    if rare_diseases:
        print(f"\n⚠️ UYARI: {len(rare_diseases)} hastalık 100'den az örnekle - overfitting riski!")
        print("Bu hastalıklar için tahminler güvenilir olmayabilir.")
    
    # SEMPTOM DAĞILIMI ANALİZİ
    symptom_freq = {}
    for col in symptom_columns:
        for symptom in df[col].dropna():
            symptom_freq[symptom] = symptom_freq.get(symptom, 0) + 1
    
    symptom_freq_sorted = dict(sorted(symptom_freq.items(), key=lambda x: x[1], reverse=True))
    print(f"\n🔝 EN SIK 10 SEMPTOM:")
    for i, (symptom, freq) in enumerate(list(symptom_freq_sorted.items())[:10], 1):
        percentage = (freq / len(df)) * 100
        print(f"  {i:2d}. {symptom:<30} - {freq:5d} kez (%{percentage:.1f})")
    
    # Her satır için binary vector oluştur
    X_binary = []
    for idx, row in df.iterrows():
        # Bu satırdaki semptomları topla
        row_symptoms = set()
        for col in symptom_columns:
            symptom = row[col]
            if pd.notna(symptom) and symptom:
                row_symptoms.add(symptom)
        
        # Binary vector: her semptom için 0/1
        binary_vector = [1 if symptom in row_symptoms else 0 for symptom in all_symptoms]
        X_binary.append(binary_vector)
    
    # DataFrame'e çevir
    X = pd.DataFrame(X_binary, columns=all_symptoms)
    
    print(f"Binary matrix oluşturuldu: {X.shape}")
    print(f"Örnek satır toplamı: {X.iloc[0].sum()} (bu satırdaki semptom sayısı)")
    print(f"Karşılık gelen hastalık: {y.iloc[0]}")

    # Label encoding
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Binary matrix kullan (CountVectorizer değil)
    X_encoded = X.values  # NumPy array olarak kullan
    
    print(f"Final X shape: {X_encoded.shape}")
    print(f"Final y shape: {y_encoded.shape}")
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y_encoded, test_size=0.2, random_state=42
    )
    
    # Model eğitimi - MAKSIMUM DOĞRULUK MOD
    print("Gelişmiş Random Forest modeli eğitiliyor...")
    print("🚀 MAKSIMUM DOĞRULUK MOD AKTİF 🚀")
    print("Parameterler:")
    print("  - n_estimators: 200 ağaç (maksimum güç)")
    print("  - max_depth: 25 (çok derin öğrenme)")
    print("  - min_samples_split: 5 (ultra hassas)")
    print("  - min_samples_leaf: 2 (maksimum detay)")
    print("  - max_features: 'sqrt' (optimal)")
    print("  - n_jobs: -1 (tüm CPU'ları kullan)")
    print("  - max_samples: 1.0 (tüm veri)")
    print("  - ccp_alpha: 0.0 (budama yok)")
    print(f"Eğitim verisi boyutu: {X_train.shape}")
    print("⚡ ULTRA DOĞRULUK ODAKLI - Tahmini süre: 5-10 dakika")
    print("Model eğitimi başladı...")
    
    # YÜKSEK DOĞRULUK İÇİN OPTİMİZE EDİLMİŞ PARAMETRELER
    model = RandomForestClassifier(
        n_estimators=200,       # 100 → 200 (daha fazla ağaç, daha yüksek doğruluk)
        max_depth=25,           # 15 → 25 (daha derin öğrenme)
        min_samples_split=5,    # 20 → 5 (çok daha hassas bölünme)
        min_samples_leaf=2,     # 10 → 2 (çok daha detaylı öğrenme)
        max_features='sqrt',    # 0.7 → 'sqrt' (optimal feature selection)
        bootstrap=True,         
        oob_score=True,         
        class_weight='balanced', 
        random_state=42, 
        n_jobs=-1,              # 4 → -1 (tüm CPU'ları kullan)
        verbose=1,
        # MAKSIMUM PERFORMANS PARAMETRELERİ
        max_samples=1.0,        # 0.9 → 1.0 (tüm veriyi kullan)
        ccp_alpha=0.0          # 0.0001 → 0.0 (budama yok, maksimum öğrenme)
    )
    
    # Model eğitimi başlat
    import time
    start_time = time.time()
    
    print("🔥 MAKSIMUM DOĞRULUK EĞİTİMİ BAŞLADI 🔥")
    model.fit(X_train, y_train)
    
    end_time = time.time()
    training_time = end_time - start_time
    print(f"✅ Eğitim tamamlandı! Süre: {training_time/60:.1f} dakika")
    
    # Out-of-bag skorunu göster
    if hasattr(model, 'oob_score_'):
        print(f"📊 Out-of-bag skoru: {model.oob_score_:.4f}")
    
    # Feature importance analizi
    feature_importance = model.feature_importances_
    top_features_idx = np.argsort(feature_importance)[-20:][::-1]  # En önemli 20 feature
    
    print(f"\n🎯 EN ÖNEMLİ 20 SEMPTOM:")
    for i, idx in enumerate(top_features_idx):
        symptom_name = all_symptoms[idx]
        importance = feature_importance[idx]
        print(f"  {i+1:2d}. {symptom_name:<30} - {importance:.4f}")
    
    # Test accuracy
    print("\n📈 Model performansı değerlendiriliyor...")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"📊 Test doğruluğu: {accuracy:.4f}")
    
    # DOĞRULUK UYARISI
    if accuracy < 0.5:
        print(f"⚠️  UYARI: Test doğruluğu %{accuracy*100:.1f} - çok düşük!")
        print(f"🔧 Öneriler:")
        print(f"   - Daha fazla veri gerekebilir")
        print(f"   - Feature engineering yapılabilir") 
        print(f"   - Hibrit sistem semptom analiziyle telafi edecek")
    elif accuracy > 0.7:
        print(f"🎉 Mükemmel! Test doğruluğu %{accuracy*100:.1f}")
    
    print(f"🏆 Model başarıyla eğitildi!")
    print(f"   - Toplam eğitim süresi: {training_time/60:.1f} dakika")
    print(f"   - Ağaç sayısı: 200")
    print(f"   - Test accuracy: {accuracy:.4f}")
    if hasattr(model, 'oob_score_'):
        print(f"   - OOB score: {model.oob_score_:.4f}")
    print(f"   - Toplam hastalık sayısı: {len(le.classes_)}")
    print(f"   - Toplam semptom sayısı: {len(all_symptoms)}")
    
    # Model ve encoder'ları kaydet
    with open(model_path, 'wb') as f:
        pickle.dump({
            'model': model,
            'label_encoder': le,
            'all_symptoms': all_symptoms,  # Tüm semptom listesi
            'accuracy': accuracy
        }, f)
    
    print(f"Model başarıyla kaydedildi: {model_path}")
    return model, le, all_symptoms, accuracy

def predict_disease_by_symptom_match(user_symptoms: str, model_data=None):
    """
    YAPAY ZEKA + SEMPTOM BAZLI HİBRİT TAHMİN SİSTEMİ
    Hem eğitilmiş ML modeli hem de semptom uyum analizi kullanır
    """
    print(f"🤖 YAPAY ZEKA + SEMPTOM ANALİZİ HİBRİT SİSTEM")
    
    # Model verilerini yükle
    if model_data is None:
        try:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(script_dir, 'enhanced_model.pkl')
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            print("✅ Eğitilmiş ML modeli yüklendi")
        except FileNotFoundError:
            return "❌ Model dosyası bulunamadı. Önce train_enhanced_model() çalıştırın."
    
    model = model_data['model']
    le = model_data['label_encoder']
    all_symptoms = model_data['all_symptoms']
    
    # 1. SEMPTOM EŞLEŞTİRME (Türkçe → İngilizce)
    matches = enhanced_symptom_matching(user_symptoms)
    
    if not matches:
        print(f"❌ Semptom eşleşmesi bulunamadı!")
        return {"error": "Hiç semptom tanımlanamadı"}
    
    user_symptom_set = set(matches.keys())
    print(f"✅ Bulunan semptomlar ({len(user_symptom_set)}): {list(user_symptom_set)}")
    
    # 2. YAPAY ZEKA MODELİ İLE TAHMİN
    print(f"\n🧠 YAPAY ZEKA MODELİ TAHMİN YAPILIYOR...")
    binary_vector = [1 if symptom in user_symptom_set else 0 for symptom in all_symptoms]
    feature_vector = pd.DataFrame([binary_vector], columns=all_symptoms)
    
    # Model tahminleri
    model_probabilities = model.predict_proba(feature_vector)[0]
    top_ml_indices = np.argsort(model_probabilities)[-5:][::-1]
    
    ml_predictions = []
    for idx in top_ml_indices:
        disease = le.inverse_transform([idx])[0]
        prob = model_probabilities[idx]
        ml_predictions.append({
            'disease': disease, 
            'ml_probability': prob,
            'ml_confidence': prob * 100
        })
    
    print("🎯 ML Model Tahminleri:")
    for i, pred in enumerate(ml_predictions, 1):
        print(f"  {i}. {pred['disease']:<35} - ML Olasılık: %{pred['ml_confidence']:.1f}")
    
    # 3. SEMPTOM UYUM ANALİZİ
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(script_dir, "augmented_as_dataset.csv")
    df = pd.read_csv(dataset_path)
    
    symptom_columns = [col for col in df.columns if col.startswith('Symptom_')]
    
    print(f"\n🔍 SEMPTOM UYUM ANALİZİ:")
    disease_symptom_matches = {}
    
    for disease in df['Disease'].unique():
        disease_rows = df[df['Disease'] == disease]
        total_match_score = 0
        total_cases = len(disease_rows)
        
        # Bu hastalıktaki tüm vakalar için
        for idx, row in disease_rows.iterrows():
            case_symptoms = set()
            for col in symptom_columns:
                symptom = row[col]
                if pd.notna(symptom) and symptom:
                    case_symptoms.add(symptom)
            
            # Hasta semptomları ile bu vakanın semptomları arasında uyum
            intersection = user_symptom_set.intersection(case_symptoms)
            union = user_symptom_set.union(case_symptoms)
            
            if len(union) > 0:
                jaccard_similarity = len(intersection) / len(union)
                total_match_score += jaccard_similarity
        
        # Bu hastalık için ortalama uyum skoru
        avg_match_score = total_match_score / total_cases if total_cases > 0 else 0
        
        if avg_match_score > 0:
            disease_symptom_matches[disease] = {
                'avg_similarity': avg_match_score,
                'total_cases': total_cases,
                'matched_symptoms': len(user_symptom_set.intersection(
                    set([symptom for _, row in disease_rows.iterrows() 
                         for col in symptom_columns 
                         for symptom in [row[col]] if pd.notna(symptom)]))
                )
            }
    
    # 3. EN UYGUN HASTALIKLARI BUL (dataset sıklığı değil, semptom uyumu)
    print(f"\n📊 SEMPTOM UYUM SKORLARI:")
    sorted_diseases = sorted(disease_symptom_matches.items(), 
                           key=lambda x: x[1]['avg_similarity'], reverse=True)
    
    top_5_by_symptoms = []
    for i, (disease, stats) in enumerate(sorted_diseases[:10], 1):
        similarity = stats['avg_similarity']
        cases = stats['total_cases']
        matched_symptoms = stats['matched_symptoms']
        
        print(f"  {i:2d}. {disease:<35} - Uyum: %{similarity*100:.1f} ({matched_symptoms} semptom, {cases} vaka)")
        
        if i <= 5:
            top_5_by_symptoms.append({
                'disease': disease,
                'symptom_similarity': similarity,
                'matched_symptom_count': matched_symptoms,
                'total_cases': cases,
                'symptom_confidence': similarity * 0.8 + (matched_symptoms / len(user_symptom_set)) * 0.2
            })
    
    # 4. AKILLI SEMPTOM ANALİZİ
    detected_diseases = [pred['disease'] for pred in ml_predictions] + [item['disease'] for item in top_5_by_symptoms]
    intelligent_analysis = intelligent_symptom_analysis(user_symptom_set, list(set(detected_diseases)))
    
    # 5. HİBRİT SKOR HESAPLAMA (ML + Semptom + Akıllı Analiz)
    print(f"\n🤖 SÜPER HİBRİT YAPAY ZEKA SİSTEMİ - ML + SEMPTOM + AKILLI ANALİZ:")
    
    # Her hastalık için ML ve semptom skorlarını birleştir
    hybrid_results = {}
    
    # ML tahminlerini sözlüğe çevir
    ml_dict = {pred['disease']: pred['ml_probability'] for pred in ml_predictions}
    symptom_dict = {item['disease']: item['symptom_confidence'] for item in top_5_by_symptoms}
    intelligent_dict = {disease: scores['final_intelligent_score'] for disease, scores in intelligent_analysis.items()}
    
    # Tüm hastalıkları birleştir
    all_diseases = set(list(ml_dict.keys()) + list(symptom_dict.keys()) + list(intelligent_dict.keys()))
    
    for disease in all_diseases:
        ml_score = ml_dict.get(disease, 0.0)  # ML skoru (0-1 arası)
        symptom_score = symptom_dict.get(disease, 0.0)  # Semptom skoru (0-1 arası)
        intelligent_score = min(intelligent_dict.get(disease, 0.0), 1.0)  # Akıllı skor (0-1 arası normalize)
        
        # SÜPER HİBRİT SKOR: %40 ML + %30 Semptom + %30 Akıllı Analiz
        hybrid_score = (ml_score * 0.4) + (symptom_score * 0.3) + (intelligent_score * 0.3)
        
        if hybrid_score > 0.1:  # Minimum threshold
            hybrid_results[disease] = {
                'ml_score': ml_score,
                'symptom_score': symptom_score,
                'intelligent_score': intelligent_score,
                'hybrid_score': hybrid_score,
                'ml_confidence': ml_score * 100,
                'symptom_confidence': symptom_score * 100,
                'intelligent_confidence': intelligent_score * 100,
                'final_confidence': hybrid_score * 100
            }
    
    # Sonuçları hibrit skora göre sırala
    sorted_hybrid = sorted(hybrid_results.items(), key=lambda x: x[1]['hybrid_score'], reverse=True)[:5]
    
    print("🏆 SÜPER HİBRİT YAPAY ZEKA TAHMİNLERİ (ML + Semptom + Akıllı Analiz):")
    for i, (disease, scores) in enumerate(sorted_hybrid, 1):
        ml_conf = scores['ml_confidence']
        symp_conf = scores['symptom_confidence']
        intel_conf = scores['intelligent_confidence']
        final_conf = scores['final_confidence']
        print(f"  {i}. {disease:<35}")
        print(f"     🤖 ML: %{ml_conf:.1f} | 🔍 Semptom: %{symp_conf:.1f} | 🧠 Akıllı: %{intel_conf:.1f} | 🎯 Final: %{final_conf:.1f}")
    
    return {
        'method': 'hybrid_ai_symptom_prediction',
        'ml_predictions': ml_predictions,
        'symptom_analysis': top_5_by_symptoms,
        'hybrid_results': sorted_hybrid,
        'recommended_disease': sorted_hybrid[0][0] if sorted_hybrid else None,
        'recommendation_confidence': sorted_hybrid[0][1]['final_confidence'] if sorted_hybrid else 0,
        'matched_symptoms': matches,
        'input_text': user_symptoms,
        'analysis': {
            'user_symptom_count': len(user_symptom_set),
            'ml_model_used': True,
            'symptom_analysis_used': True,
            'hybrid_ai_system': True
        }
    }

def test_symptom_matching():
    """Sadece semptom eşleştirmeyi test eden fonksiyon"""
    print("🔍 SEMPTOM EŞLEŞTİRME TESTİ")
    print("=" * 60)
    
    test_symptoms = "Son zamanlarda çok kaygılıyım ve sürekli endişeliyim. Kalp çarpıntım var, nefes alamıyorum, göğsümde sıkışma hissi var. Bazen çok hızlı nefes alıyorum ve korku hissediyorum."
    
    print(f"🎯 Test cümlesi:")
    print(f"'{test_symptoms}'")
    print("\n" + "=" * 60)
    
    # Semptom eşleştirmesini çalıştır
    matches = enhanced_symptom_matching(test_symptoms)
    
    print("\n" + "=" * 60)
    print("📋 SONUÇ ÖZET:")
    print(f"✅ Toplam {len(matches)} semptom tespit edildi")
    print("\n🏆 BULUNAN SEMPTOMLAR ve GÜVEN SKORLARI:")
    
    if matches:
        for i, (semptom, skor) in enumerate(sorted(matches.items(), key=lambda x: x[1], reverse=True), 1):
            print(f"  {i:2d}. {semptom:<35} - Güven: %{skor:.1f}")
    else:
        print("  ❌ Hiç semptom bulunamadı!")
    
    print("\n" + "=" * 60)
    return matches

if __name__ == "__main__":
    print("🤖 HİBRİT YAPAY ZEKA + SEMPTOM ANALİZİ SİSTEMİ")
    print("=" * 60)
    print("✨ ML Model + Semptom Uyum Analizi = Güçlü Tahmin")
    
    # İlk olarak semptom eşleştirmeyi test et
    print("\n🧪 1. AŞAMA: SEMPTOM EŞLEŞTİRME TESTİ")
    test_matches = test_symptom_matching()
    
    print("\n🤖 2. AŞAMA: YAPAY ZEKA MODELİ EĞİTİMİ")
    print("=" * 50)
    
    # Model eğit
    result = train_enhanced_model()
    
    if result:
        print("\n🎯 3. AŞAMA: HİBRİT YAPAY ZEKA TAHMİN TESTİ")
        print("=" * 50)
        
        # Test semptomları
        test_symptoms = "Son zamanlarda çok kaygılıyım ve sürekli endişeliyim. Kalp çarpıntım var, nefes alamıyorum, göğsümde sıkışma hissi var. Bazen çok hızlı nefes alıyorum ve korku hissediyorum."
        
        # HİBRİT YAPAY ZEKA TAHMİNİ (ML + Semptom Analizi)
        prediction = predict_disease_by_symptom_match(test_symptoms)
        
        if prediction and isinstance(prediction, dict) and 'hybrid_results' in prediction:
            print(f"\n📝 Girilen semptomlar: {test_symptoms}")
            print(f"🏆 YAPAY ZEKA ÖNERİSİ: {prediction['recommended_disease']}")
            print(f"📊 AI Güven skoru: %{prediction['recommendation_confidence']:.1f}")
            
            print(f"\n🎯 HİBRİT YAPAY ZEKA SONUÇLARI:")
            for i, (disease, scores) in enumerate(prediction['hybrid_results'], 1):
                final_conf = scores['final_confidence']
                print(f"  {i}. {disease:<35} - AI Skoru: %{final_conf:.1f}")
                
        elif isinstance(prediction, str):
            print(f"📝 Girilen semptomlar: {test_symptoms}")
            print(f"❌ Sonuç: {prediction}")
        else:
            print("❌ Test sırasında bir sorun oluştu.")
            
        print(f"\n🤖 HİBRİT YAPAY ZEKA SİSTEMİ HAZIR!")
        print(f"💡 Bu sistem hem ML modelini hem semptom analizini kullanır.")
