# 📊 YouTube Yorumlarında BERT Duygu Analizi & Etkileşimli Karar Destek Panosu

> **Canlı Demo:** [İnteraktif Panoyu Görüntüle](https://yasemissa.github.io/youtube-duygu-analizi-panosu/)

YouTube Data API ile 4 farklı konu alanındaki 9 videodan toplanan **6.972 ham yorumun** temizlenip **6.114 net yoruma** indirilmesi, ön eğitimli **BERT** modeliyle duygu etiketlemesi yapılması ve 4 klasik makine öğrenmesi modelinin **%64,7 taban doğruluğa** karşı kıyaslanmasını içeren uçtan uca veri bilimi projesidir.

## ✨ Öne Çıkan Özellikler
- **Tıklanabilir Konu & Video Filtreleme:** 4 konu ve 9 video arasında anında geçiş, dinamik KPI ve grafik güncellemesi.
- **0–100 Min-Max Normalize Kelime Analizi:** Gökkuşağı ölçeği yerine tek renk tonlu (açıktan koyuya) sıralı skala ve *Tümü / Olumlu / Olumsuz* ayrımı.
- **BERT Referanslı Model Karşılaştırması:** Lojistik Regresyon, Random Forest, Naive Bayes ve MLP modellerinin taban değerle (%64,7) kıyaslanması.
- **Akademik Tasarım Standartları:** Temiz açık zemin, kurumsal orman yeşili (`#15803d`) ve kiremit kırmızısı (`#b9382c`) kontrastı, her grafikte sayı + yüzde gösterimi.

## 📈 Model Doğruluk Sonuçları (Test Seti)
| Model | Türkçe Videolar | İngilizce Videolar |
| :--- | :---: | :---: |
| **Lojistik Regresyon** | **%79,66** | **%74,14** |
| Random Forest | %78,63 | %69,75 |
| Multinomial Naive Bayes | %78,29 | %72,41 |
| Yapay Sinir Ağı (MLP) | %74,87 | %67,71 |

*Referans (Taban Doğruluk): **%64,7** (en sık sınıf oranı).*

## 🛠️ Kullanılan Teknolojiler
`Python` • `pandas` • `BERT` • `scikit-learn` • `Plotly` • `HTML/CSS/JS` • `GitHub Pages`

## 📂 Proje Dosyaları
- `index.html` — Tek başına çalışan etkileşimli karar destek panosu.
- `YouTube_Duygu_Analizi_Projesi.ipynb` — Veri çekme, ön işleme, BERT ve ML modelleme kodları.
- `islenmis_veri.csv` / `model_sonuclari.csv` — Temizlenmiş veri ve model metrikleri.
