# YouTube Yorum Duygu Analizi ve ML Model Karşılaştırması

Canlı Pano: https://yasemissa.github.io/youtube-duygu-analizi-panosu/

YouTube Data API v3 üzerinden 4 farklı konu başlığındaki 9 videodan (Türkçe ve İngilizce) toplanan yorumların temizlenmesi, BERT ile duygu etiketlemesinin yapılması ve TF-IDF + klasik makine öğrenmesi modellerinin karşılaştırılması.

## Veri ve Yöntem

1. **Veri Toplama:** YouTube Data API ile video başına maksimum 800 yorum olmak üzere toplam **6.972 ham yorum** çekildi.
2. **Ön İşleme:** Eksik ve tekrar eden kayıtlar, linkler ve özel karakterler temizlendi. Nötr sınıfı hariç tutularak ikili sınıflandırma (Olumlu / Olumsuz) için **6.114 net yorumluk** veri seti oluşturuldu.
3. **Etiketleme:** `nlptown/bert-base-multilingual-uncased-sentiment` modeli ile 1-2 yıldız *Olumsuz*, 4-5 yıldız *Olumlu* olarak etiketlendi.
4. **Modelleme:** Veriler Türkçe ve İngilizce olarak ayrıldı (%80 eğitim, %20 test, `stratify=y`). `TfidfVectorizer(max_features=3000)` ile vektörleştirilen metinler dört farklı modelle eğitildi.

## Sonuçlar (Test Seti Doğruluğu)

Veri setindeki çoğunluk sınıfı (Olumsuz) oranı **%64,7**'dir. Modeller bu taban değere (baseline) karşı değerlendirilmiştir.

| Model | Türkçe Seti | İngilizce Seti |
| :--- | :---: | :---: |
| Logistic Regression | **%79,66** | **%74,14** |
| Random Forest | %78,63 | %69,75 |
| Multinomial Naive Bayes | %78,29 | %72,41 |
| MLP Classifier | %74,87 | %67,71 |

Lojistik Regresyon her iki dilde de en yüksek doğruluğa ulaşmıştır. Türkçe setteki skorların görece yüksek çıkması, konu gruplarındaki (özellikle Kilo ve Metabolizma videoları) sınıf dengesizliğiyle ilişkilidir.

## Karar Destek Panosu (`index.html`)

Modellerin çıktılarını ve veri dağılımını incelemek için Plotly ve saf HTML/JS kullanılarak tek başına çalışabilen bir arayüz hazırlandı.

- **Filtreleme:** Konu grubu ve tekil video bazında dinamik KPI ve grafik güncellemesi.
- **Metin Madenciliği:** En sık geçen 15 kelimenin 0-100 min-max normalizasyonu ve tek renk tonlu (sequential) ölçekle gösterimi.
- **Görselleştirme Kuralları:** Renk karmaşasından kaçınılmış; olumlu/doğruluk serilerinde `#15803d`, olumsuz/taban çizgisi serilerinde `#b9382c` kontrastı kullanılmıştır.

## Dosya Yapısı

- `YouTube_Duygu_Analizi_Projesi.ipynb`: Veri çekme, BERT etiketleme, EDA ve model eğitim kodları. (API anahtarı kaldırılmıştır.)
- `islenmis_veri.csv`: Etiketlenmiş ve temizlenmiş veri seti.
- `model_sonuclari.csv`: Model doğruluk metrikleri.
- `index.html`: GitHub Pages üzerinden sunulan etkileşimli pano.

## Gereksinimler ve Çalıştırma

Kodları tekrar çalıştırmak için Google Colab veya yerel bir Jupyter ortamında aşağıdaki kütüphaneler yeterlidir:

```bash
pip install pandas scikit-learn transformers torch google-api-python-client matplotlib seaborn
