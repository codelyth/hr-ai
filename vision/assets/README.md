# Model kaynakları ve lisanslar

## YuNet yüz algılama

- Dosya: `face_detection_yunet_2026may.onnx`
- Kaynak: <https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet>
- Lisans: MIT
- Kullanım: yüz kutusu, güven skoru ve beş hizalama noktası

## MobileFaceNet yüz ifadesi

- Dosya: `facial_expression_recognition_mobilefacenet_2022july.onnx`
- Kaynak: <https://github.com/opencv/opencv_zoo/tree/main/models/facial_expression_recognition>
- Lisans: Apache-2.0
- Eğitim/değerlendirme referansı: RAF-DB, OpenCV Zoo tarafından bildirilen yedi
  temel sınıf (`angry`, `disgust`, `fearful`, `happy`, `neutral`, `sad`,
  `surprised`)

Bu iki model yüz algılama ve temel yüz ifadesi sınıflandırması içindir. Stres,
yalan veya doğruluk tespiti yaptıkları iddia edilmez. Bu başlıklar ancak ayrı,
belgelenmiş veriler ve kişi-bağımsız değerlendirmelerle eğitildiğinde açılır.

## Entegrasyon test görüntüsü

- Dosya: `native/tests/data/lena.jpg`
- Kaynak: <https://github.com/opencv/opencv/blob/4.x/samples/data/lena.jpg>
- Kullanım: yalnızca deterministik yüz/model entegrasyon testi

## MediaPipe Face Landmarker

- Dosya: `face_landmarker.task`
- Çalışma kitaplığı: Python paketindeki `mediapipe/tasks/c/libmediapipe.dll`
- Kaynak: <https://github.com/google-ai-edge/mediapipe/tree/master/mediapipe/tasks/c/vision/face_landmarker>
- Lisans: Apache-2.0
- Kullanım: yüz başına 478 normalize 3B landmark ve 52 blendshape
