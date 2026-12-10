# Store Separation Tracker: Yapılanlar Özeti

Tarih: 09.12.2026 · Kapsam: arayüze kadar olan çalışma (Adım 0-11)

Görüntüden, üzerinde AprilTag bulunan bir store'un 6DoF pose'unu (X, Y, Z, roll, pitch, yaw) ölçen ve bir referansla karşılaştıran bir sistem kuruldu. Çalışma, gerçek test verisi olmadığı için **kontrollü sentetik veri** üzerinde yapıldı.

## Yapılanlar

| # | Yapılan |
|---|---|
| 0 | Çalışma ortamı ve klasör düzeni |
| 1 | Koordinat takımları (platform, body, kamera), rotation ve dönüşüm fonksiyonları |
| 2 | Eglin store CAD modeli (STEP) incelendi, CG merkezli mesh'e çevrildi |
| 3 | Blender elle tanındı, kamera modeli ve K matrisi hesaplandı |
| 4 | Sahne tek config dosyasından script ile kuruluyor, kamera modeli yazıldı |
| 5 | Gövdeye 32 AprilTag yerleştirildi, her köşenin 3D koordinatı hesaplandı |
| 6 | Hareket (reference trajectory) analitik fonksiyonlarla tanımlandı. Bir senaryo Eglin deney verisine (PID94) fit edildi |
| 7 | 800 fps görüntü, her kare için ground truth, kamera ve marker dosyaları üretiliyor. Görüntü–ground truth uyumu doğrulanıyor |
| 8 | Her karede AprilTag detection |
| 9 | PnP ile kare bazında 6DoF pose (RANSAC, SQPnP, Levenberg-Marquardt) |
| 10 | Referansla karşılaştırma, grafikler ve rapor (tek komut) |
| 11 | Girdi doğrulamalı, marker'ları ve sonuçları gösteren arayüz |

Kod 71 otomatik testle sınanıyor.

## Sonuçlar (ideal sentetik veri, ilk 0,5 s)

Altı eksenin de hareketli olduğu örnek senaryoda (401 kare) **401/401 karede pose** üretildi.

| | X | Y | Z | roll | pitch | yaw |
|---|---|---|---|---|---|---|
| RMSE | 0,68 mm | 3,48 mm | 3,02 mm | 0,42° | 0,11° | 0,17° |

Bu sonuç (`data/scenario_6dof`), `configs/scene.toml`'dakinden farklı bir kamera yerleşimiyle (28 mm lens) alınmıştır. Diğer beş veri setinde de 0-0,5 s'de benzer büyüklükte sonuç alındı. İki setin 1 s'lik tam analizinde pose'un kesintisiz üretildiği süre 0,64 ve 0,68 s.

Detection: ilk 0,5 s'de markersız kare yok, köşe hatası ortalama 0,46-0,51 px.

## Sırada Değerlendirilebilecek Adımlar

1. Karşılaştırma turu: marker türü, tag boyutu, ön işleme, PnP yöntemleri, gürültü ve marker yerleştirme hatası duyarlılığı.
2. Kalman filter ile hız ve ivme kestirimi.
3. Camera calibration.
4. Teslim paketi.
