# 🏥 Gelişmiş Türkçe NLP Semptom Checker

Bu proje, büyük miktardaki semptom verisini kullanarak gelişmiş Türkçe doğal dil işleme (NLP) teknikleriyle hastalık tahmini yapan bir web uygulamasıdır.

## 🚀 Özellikler

- **Gelişmiş Türkçe NLP**: Stanza ve TurkishNLP kütüphaneleri ile güçlendirilmiş
- **Büyük Dataset**: 246,947+ satırlık kapsamlı semptom verisi
- **Lemmatization**: Türkçe kelimelerin kök hallerine çevirme
- **Akıllı Eşleştirme**: Fuzzy matching ve semantik benzerlik
- **Web Arayüzü**: Modern ve kullanıcı dostu tasarım
- **Gerçek Zamanlı Analiz**: Hızlı semptom analizi
- **Geri Bildirim Sistemi**: Kullanıcı değerlendirmeleri
- **Fallback Sistemi**: Gelişmiş NLP yoksa basit eşleştirme

## 📋 Gereksinimler

- Python 3.8+
- 8GB+ RAM (büyük dataset için)
- Internet bağlantısı (Stanza modelini indirmek için)

## 🔧 Kurulum

### 1. Python Sanal Ortamı Oluşturun

```bash
# Windows
python -m venv nlp_env
nlp_env\Scripts\activate

# Linux/Mac
python3 -m venv nlp_env
source nlp_env/bin/activate
```

### 2. Gerekli Kütüphaneleri Yükleyin

```bash
pip install -r requirements.txt
```

### 3. Stanza Türkçe Modelini İndirin

```python
import stanza
stanza.download('tr')
```

## 🎯 Kullanım

### 1. Model Eğitimi

İlk olarak modeli eğitmeniz gerekir:

```bash
python train_model_enhanced.py
```

Bu işlem:
- Dataset'i yükler (246,947+ satır)
- Gelişmiş NLP işlemleri yapar
- Random Forest modelini eğitir
- Model dosyasını kaydeder (`enhanced_model.pkl`)

### 2. Web Uygulamasını Başlatın

```bash
python flask_app_enhanced.py
```

Uygulama şu adreste çalışacak: http://localhost:5000

## 📊 Teknik Detaylar

### NLP Pipeline

1. **Metin Normalleştirme**: Küçük harf, noktalama temizleme
2. **Tokenization**: Kelimelere ayırma
3. **Lemmatization**: Kök forma çevirme (Stanza ile)
4. **Stopword Removal**: Gereksiz kelimeleri çıkarma
5. **Fuzzy Matching**: Benzer kelimeleri bulma

### Model Yapısı

- **Algoritma**: Random Forest (200 ağaç)
- **Feature Engineering**: Binary encoding + TF-IDF
- **Cross Validation**: Stratified split
- **Evaluation**: Accuracy, Precision, Recall

### Desteklenen Semptomlar

Sistem 100+ farklı semptom kategorisini destekler:
- Genel belirtiler (ateş, yorgunluk, baş ağrısı)
- Solunum sistemi (öksürük, nefes darlığı)
- Sindirim sistemi (mide bulantısı, karın ağrısı)
- Kas-iskelet sistemi (eklem ağrısı, kas ağrısı)
- Deri problemleri (kaşıntı, döküntü)
- Sinir sistemi (baş dönmesi, uyku bozukluğu)
- Ve daha fazlası...

## 🔍 API Endpoints

### POST /predict
Semptom analizi yapar.

```json
{
    "symptoms": "Başım ağrıyor ve ateşim var",
    "session_id": "optional-session-id"
}
```

### POST /feedback
Kullanıcı geri bildirimi alır.

```json
{
    "session_id": "session-id",
    "rating": 1-4,
    "comments": "İsteğe bağlı yorum"
}
```

### GET /stats
Uygulama istatistiklerini döndürür.

### GET /health
Sistem sağlığını kontrol eder.

## 🎨 Web Arayüzü Özellikleri

- **Responsive Design**: Mobil uyumlu
- **Modern UI**: Gradient renkler ve animasyonlar
- **Örnek Semptomlar**: Hızlı test için hazır örnekler
- **Güven Skoru**: Tahminin güvenilirlik seviyesi
- **Eşleşen Semptomlar**: Tespit edilen semptomların görselleştirilmesi
- **NLP Durum Göstergesi**: Hangi NLP sisteminin aktif olduğu

## 📈 Performans

- **Dataset Boyutu**: 246,947 satır
- **Model Boyutu**: ~50MB
- **Tahmin Süresi**: <1 saniye
- **Memory Usage**: ~2GB (büyük dataset nedeniyle)
- **Accuracy**: %85+ (test verisi üzerinde)

## 🛠️ Geliştirme

### Yeni Semptom Ekleme

`ENHANCED_SYMPTOM_MAPPING` sözlüğüne yeni semptomlar ekleyebilirsiniz:

```python
ENHANCED_SYMPTOM_MAPPING = {
    "new_symptom": ["türkçe_karşılık1", "türkçe_karşılık2"],
    # ...
}
```

### Yeni Hastalık Ekleme

`_DISEASE_TR_OVERRIDES` sözlüğüne yeni hastalık çevirileri ekleyebilirsiniz:

```python
_DISEASE_TR_OVERRIDES = {
    "english_disease": "Türkçe Hastalık Adı",
    # ...
}
```

## ⚠️ Önemli Notlar

- Bu uygulama sadece **bilgilendirme amaçlıdır**
- Kesin tanı için mutlaka **doktora başvurun**
- Büyük dataset nedeniyle ilk yükleme uzun sürebilir
- Model eğitimi yaklaşık 10-15 dakika sürer (dataset boyutuna bağlı)

## 🐛 Sorun Giderme

### Stanza Yükleme Problemi
```bash
pip install stanza --upgrade
python -c "import stanza; stanza.download('tr')"
```

### Memory Hatası
- Daha fazla RAM ayırın
- Dataset'i küçült (sampling yaparak)
- Batch processing kullanın

### Port Çakışması
Flask uygulamasında port numarasını değiştirin:
```python
app.run(debug=True, host='0.0.0.0', port=5001)
```

## 📝 Changelog

### v2.0.0 (2025-08-27)
- Gelişmiş Türkçe NLP desteği
- Stanza ve TurkishNLP entegrasyonu
- Büyük dataset desteği (246K+ satır)
- Lemmatization ve advanced matching
- Improved web UI
- Performance optimizations

### v1.0.0
- Temel semptom checker
- Basit NLP
- Küçük dataset

## 🤝 Katkıda Bulunma

1. Fork edin
2. Feature branch oluşturun
3. Değişikliklerinizi commit edin
4. Pull request gönderin

## 📄 Lisans

Bu proje MIT lisansı altında lisanslanmıştır.

## 👥 Ekip

- **NLP Geliştirici**: Gelişmiş Türkçe NLP sistemi
- **Backend Developer**: Flask API ve model entegrasyonu
- **Frontend Developer**: Modern web arayüzü
- **Data Scientist**: Model optimizasyonu ve analiz

---

**Not**: Bu sistem sadece bilgilendirme amaçlıdır ve tıbbi tavsiye vermez. Sağlık sorunlarınız için mutlaka sağlık profesyonellerine başvurun.
