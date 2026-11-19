# Native görüntü motoru kararı

## Dil sınırı

- Eğitim, veri hazırlama ve model değerlendirme: Python/PyTorch
- Canlı inference çekirdeği: C++20
- Dış entegrasyon: saf C ABI
- Model dağıtımı: OpenCV DNN/ONNX CPU, ardından ONNX Runtime CUDA ve TensorRT
- Görüntü işleme: OpenCV C++

## Dağıtım çıktıları

```text
vision_core.dll
vision_core.h
model.onnx
config.json
```

`vision_core.h` hem C hem C++ uygulamalarından çağrılabilir. ABI içinde STL türü,
exception veya C++ sınıfı dışarı çıkarılmaz. Motor opaque handle kullanır.

## Aşamalar

1. **Tamamlandı:** C ABI, frame doğrulama, kalite ölçümleri ve smoke test
2. **Tamamlandı:** OpenCV C++ kamera/video girişi ve JSONL kaydı
3. **Tamamlandı:** YuNet ONNX yüz algılama, kutu ve beş hizalama noktası
4. **Tamamlandı:** çoklu kişi `track_id`, kayıp toleransı ve rijit/rijit-olmayan hareket
5. **Tamamlandı:** yedi temel duygu modeli, softmax, belirsizlik ve kimlik bazlı EMA
6. **Tamamlandı:** MediaPipe C API ile 478 adet 3B landmark ve 52 blendshape
7. **Sıradaki:** ring buffer ve onset/apex/offset aday spotting
8. Stres modeli ve araştırma amaçlı deception başlığı
9. Pose/Hands native inference ve çok-modlu fusion
10. Python–native parity testleri
11. ONNX Runtime CUDA, TensorRT/FP16 optimizasyonu

## MediaPipe native köprüsü

`libmediapipe.dll` dinamik yüklenir; `MpFaceLandmarkerCreate`,
`MpFaceLandmarkerDetectForVideo` ve ilgili görüntü/sonuç yaşam döngüsü fonksiyonları
saf C ABI üzerinden çağrılır. Kareler BGR'den sRGB'ye çevrilir ve monoton zaman
damgasıyla video modunda işlenir. Sonuçlar YuNet yüz kutularıyla IoU üzerinden
eşlenir, ardından proje içindeki `track_id` katmanına girer.

Landmark koordinatları MediaPipe'nin normalize görüntü koordinatlarıdır. Blendshape
değerleri 52 elemanlı sabit indeks sözleşmesiyle C ABI, önizleme ve JSONL'e aynı
sırada aktarılır.

`lie/truth` alanlarının ABI'de bulunması, bunların doğrulanmış bir yalan dedektörü
olduğu anlamına gelmez. Bu başlık bağlandığında araştırma hipotezi olarak,
belirsizlik ve kalibrasyon değerleriyle raporlanır; işe alım kararına uygunluk
bayrağı C ABI ve kayıt şemasında daima kapalıdır.
