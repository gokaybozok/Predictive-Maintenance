# BEDAŞ Prediktif Bakım Sistemi - Kullanıcı Kılavuzu

## 1. Giriş

Bu kılavuz, BEDAŞ Prediktif Bakım Sistemi'nin kurulumu ve kullanımı hakkında bilgi vermektedir.

## 2. Sistem Gereksinimleri

### 2.1 Yazılım
- Python 3.8 veya üzeri
- pip (Python paket yöneticisi)
- Web tarayıcı (Chrome, Firefox önerilir)

### 2.2 Donanım (Minimum)
- 8 GB RAM
- 10 GB boş disk alanı
- İnternet bağlantısı (ilk kurulum için)

### 2.3 GPU (LSTM Eğitimi için)
- NVIDIA GPU (CUDA destekli)
- Veya Google Colab (ücretsiz GPU)

## 3. Kurulum

### 3.1 Projeyi İndirme
```bash
cd /path/to/project
```

### 3.2 Bağımlılıkları Yükleme
```bash
pip install -r requirements.txt
```

### 3.3 Klasör Yapısını Oluşturma
```bash
python main.py --mode setup
```

## 4. Veri Setlerini Yerleştirme

Aşağıdaki veri setlerini `data/raw/` klasörüne yerleştirin:

| Dosya Adı | Açıklama |
|-----------|----------|
| `transformer_dga.csv` | DGA transformatör verileri |
| `ETDataset/` | ETDataset klasörü |
| `ai4i_2020.csv` | AI4I 2020 verileri |
| `power_faults.csv` | Güç sistemi arızaları |
| `ibb_outages.csv` veya `.xlsx` | İBB kesinti verileri |

## 5. Veri Ön İşleme

```bash
python main.py --mode preprocess
```

Bu komut:
- Tüm veri setlerini yükler
- Eksik değerleri doldurur
- Özellik mühendisliği yapar
- Train/test bölmesi oluşturur
- İşlenmiş verileri `data/splits/` klasörüne kaydeder

## 6. Model Eğitimi

### 6.1 Yerel Eğitim (CPU)
```bash
python main.py --mode train
```

⚠️ **Not:** LSTM modeli için Colab kullanmanız önerilir.

### 6.2 Google Colab'da Eğitim

1. `notebooks/` klasöründeki notebook'ları Colab'a yükleyin
2. GPU çalışma zamanı seçin: Runtime > Change runtime type > GPU
3. Notebook hücrelerini sırayla çalıştırın
4. Eğitilmiş modelleri indirin

### 6.3 Notebook Sırası

1. `01_data_exploration.ipynb` - Veri keşfi
2. `02_dataset1_dga_training.ipynb` - DGA modeli
3. `03_dataset2_lstm_training.ipynb` - LSTM modeli (GPU gerekli)
4. `04_dataset3_baseline.ipynb` - Baseline model
5. `05_dataset4_faults.ipynb` - Arıza sınıflandırıcı
6. `06_model_evaluation.ipynb` - Model değerlendirme

## 7. Dashboard'u Çalıştırma

```bash
streamlit run dashboard/app.py
```

Tarayıcınızda `http://localhost:8501` adresini açın.

## 8. Dashboard Kullanımı

### 8.1 Ana Sayfa
- **Risk Metrikleri:** Kritik, yüksek, orta ve düşük riskli transformatör sayıları
- **Sağlık Göstergesi:** Sistem geneli ortalama sağlık skoru
- **Bakım Öncelik Listesi:** En acil bakım gerektiren transformatörler
- **Trend Grafiği:** Son 30 günlük sağlık trendi

### 8.2 ML Tahminleri
1. DGA değerlerini girin (H₂, CH₄, C₂H₄, vb.)
2. "Tahmin Yap" butonuna tıklayın
3. Sonuçları inceleyin:
   - Sağlık İndeksi (0-100)
   - Arıza Olasılığı
   - Tahmini Kalan Ömür
   - Bakım Önceliği

### 8.3 İBB Analizi
- **Bölgesel Analiz:** En çok kesinti yaşanan bölgeler
- **Neden Analizi:** Kesinti nedenlerinin dağılımı
- **Zaman Analizi:** Günlük kesinti sayısı trendi

### 8.4 Model Performansı
- Her model için doğruluk metrikleri
- Karışıklık matrisleri
- Hedef performans karşılaştırması

## 9. Sağlık İndeksi Yorumlama

| Skor | Durum | Aksiyon |
|------|-------|---------|
| 80-100 | 🟢 İyi | Rutin bakım |
| 60-80 | 🟡 Orta | Planlı bakım |
| 40-60 | 🟠 Riskli | Yakın takip |
| 0-40 | 🔴 Kritik | Acil müdahale |

## 10. Arıza Tipleri

| Tip | Açıklama | Belirti |
|-----|----------|---------|
| Normal | Arıza yok | Tüm gazlar normal |
| Partial_Discharge | Kısmi deşarj | Yüksek H₂ |
| Low_Medium_Thermal | Düşük-orta ısıl | Yüksek CH₄ |
| High_Temperature_Thermal | Yüksek ısıl | Yüksek C₂H₄ |
| Arc_Discharge | Ark deşarjı | Yüksek C₂H₂ |

## 11. Sorun Giderme

### 11.1 Dashboard Açılmıyor
```bash
pip install --upgrade streamlit
streamlit run dashboard/app.py --server.port 8502
```

### 11.2 Model Yüklenmiyor
- `models/` klasöründe `.pkl` dosyalarının olduğunu kontrol edin
- Önce `python main.py --mode train` çalıştırın

### 11.3 Veri Bulunamıyor
- `data/raw/` klasörüne veri setlerini yerleştirdiğinizden emin olun
- `python main.py --mode check` ile kontrol edin

## 12. İletişim

**Geliştirici:** Gökay  
**Kurum:** Kadir Has Üniversitesi  
**Proje:** BEDAŞ Bitirme Projesi

---

*Bu doküman BEDAŞ Prediktif Bakım Sistemi v1.0 için hazırlanmıştır.*
