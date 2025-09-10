#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gelişmiş Türkçe NLP Semptom Checker - Başlatıcı
Bu script tüm kurulum ve başlatma işlemlerini otomatikleştirir
"""

import os
import sys
import subprocess
import importlib.util
from pathlib import Path

def check_package(package_name):
    """Paketin yüklü olup olmadığını kontrol et"""
    spec = importlib.util.find_spec(package_name)
    return spec is not None

def install_package(package_name):
    """Paketi yükle"""
    print(f"📦 {package_name} yükleniyor...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package_name])
        return True
    except subprocess.CalledProcessError:
        print(f"❌ {package_name} yüklenirken hata oluştu")
        return False

def check_and_install_requirements():
    """Gerekli paketleri kontrol et ve yükle"""
    required_packages = [
        "pandas", "numpy", "scikit-learn", "flask", 
        "fuzzywuzzy", "python-Levenshtein", "stanza"
    ]
    
    missing_packages = []
    
    for package in required_packages:
        if not check_package(package):
            missing_packages.append(package)
    
    if missing_packages:
        print(f"🔍 Eksik paketler tespit edildi: {', '.join(missing_packages)}")
        for package in missing_packages:
            if not install_package(package):
                return False
        print("✅ Tüm paketler başarıyla yüklendi")
    else:
        print("✅ Tüm gerekli paketler zaten yüklü")
    
    return True

def download_stanza_model():
    """Stanza Türkçe modelini indir"""
    try:
        import stanza
        print("📥 Stanza Türkçe modeli kontrol ediliyor...")
        
        # Model var mı kontrol et
        if not Path(stanza.DEFAULT_MODEL_DIR + "/tr").exists():
            print("📥 Stanza Türkçe modeli indiriliyor... (Bu işlem birkaç dakika sürebilir)")
            stanza.download('tr', verbose=False)
            print("✅ Stanza Türkçe modeli başarıyla indirildi")
        else:
            print("✅ Stanza Türkçe modeli zaten mevcut")
        return True
    except Exception as e:
        print(f"❌ Stanza model indirme hatası: {e}")
        return False

def check_model_file():
    """Model dosyasının var olup olmadığını kontrol et"""
    model_path = Path("enhanced_model.pkl")
    return model_path.exists()

def train_model():
    """Modeli eğit"""
    print("🤖 Model eğitimi başlatılıyor...")
    try:
        from train_model_enhanced import train_enhanced_model
        result = train_enhanced_model()
        if result:
            print("✅ Model başarıyla eğitildi!")
            return True
        else:
            print("❌ Model eğitimi başarısız!")
            return False
    except Exception as e:
        print(f"❌ Model eğitimi hatası: {e}")
        return False

def start_flask_app():
    """Flask uygulamasını başlat"""
    print("🚀 Web uygulaması başlatılıyor...")
    try:
        subprocess.run([sys.executable, "flask_app_enhanced.py"])
    except KeyboardInterrupt:
        print("\n👋 Uygulama durduruldu")
    except Exception as e:
        print(f"❌ Web uygulaması başlatma hatası: {e}")

def main():
    """Ana fonksiyon"""
    print("=" * 60)
    print("🏥 Gelişmiş Türkçe NLP Semptom Checker")
    print("=" * 60)
    
    # 1. Paket kontrolü ve kurulumu
    if not check_and_install_requirements():
        print("❌ Paket kurulumu başarısız. Çıkılıyor.")
        return
    
    # 2. Stanza model indirme
    if not download_stanza_model():
        print("⚠️ Stanza modeli indirilemedi, basit NLP kullanılacak")
    
    # 3. Model kontrol ve eğitimi
    if not check_model_file():
        print("🔍 Model dosyası bulunamadı, eğitim başlatılıyor...")
        if not train_model():
            print("❌ Model eğitimi başarısız. Çıkılıyor.")
            return
    else:
        print("✅ Model dosyası mevcut")
    
    # 4. Web uygulamasını başlat
    print("\n🌐 Web uygulaması başlatılıyor...")
    print("📍 Adres: http://localhost:5000")
    print("⏹️  Durdurmak için Ctrl+C basın")
    print("-" * 60)
    
    start_flask_app()

if __name__ == "__main__":
    main()
