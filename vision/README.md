# Micro-Expression Vision Module

Video dosyası ve canlı kamera için ortak zaman ekseninde çalışan görüntü analiz modülüdür.

İlk sürümün kapsamı:

- video/kamera karelerini güvenli biçimde okumak;
- milisaniye tabanlı zaman damgası üretmek;
- blur, parlaklık ve kontrast kalite ölçümleri;
- birden fazla kişi için `track_id` destekleyen veri sözleşmesi;
- yüz, beden ve el landmark çıktıları için standart şema;
- bütün duygu/state alanlarıyla `lie` ve `truth` olasılıklarını taşıyan çıktı şeması;
- MediaPipe adaptörü için bağımsız arayüz;
- ses modülüyle `session_id`, `start_ms`, `end_ms` üzerinden birleşme.

Bu modülün `lie/truth` değerleri model tahminidir. Çıktı şeması bunları taşır ancak ilk
altyapı aşaması henüz eğitilmiş bir deception modeli içermez.

## Ortam

MediaPipe uyumluluğu nedeniyle Python 3.11 veya 3.12 kullanın. Makinedeki varsayılan
Python 3.13 ise ayrı bir sanal ortam oluşturun.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[mediapipe,dev]"
```

## İlk doğrulama

```powershell
vision-module inspect-video --input .\sample.mp4 --output .\outputs\frames.jsonl
vision-module inspect-camera --camera 0 --max-frames 300
python -m pytest
```

## Ana aşamalar

1. Medya, kalite ve veri sözleşmesi
2. MediaPipe Face/Pose/Hands çıkarımı
3. Çoklu kişi takibi ve aday seçimi
4. Yüz hizalama, ROI ve optik akış
5. Mikro-ifade onset/apex/offset spotting
6. AU, duygu, stress ve `lie/truth` başlıkları
7. Dosya ve canlı API
8. Ses modülüyle zamansal fusion

## Native C/C++ çekirdek

Canlı ürün motoru C++20 ile geliştirilir ve dışarıya saf C ABI sunar. Native motor
şu anda kalite ölçümü, OpenCV 5 video/kamera girişi, YuNet yüz algılama, kararlı
`track_id`, yüz/baş hareket ölçümleri, beş yüz hizalama noktası, yedi temel duygu
olasılığı, MediaPipe üzerinden 478 adet 3B yüz noktası, 52 blendshape ve kare
bazlı JSONL kaydı üretir.

```powershell
$env:PATH = "$env:LOCALAPPDATA\Microsoft\WinGet\Links;C:\msys64\ucrt64\bin;$env:PATH"
cmake -S native -B native\build-opencv -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_C_COMPILER=C:/msys64/ucrt64/bin/gcc.exe `
  -DCMAKE_CXX_COMPILER=C:/msys64/ucrt64/bin/g++.exe `
  -DOpenCV_DIR=C:/msys64/ucrt64/lib/cmake/opencv5
cmake --build native\build-opencv
ctest --test-dir native\build-opencv --output-on-failure
```

Üretilen ana dosyalar:

```text
native/build-opencv/libvision_core.dll
native/include/vision_core.h
```

Kolay çalıştırma betiği gerekli MSYS2 DLL dizinlerini PATH'e ekler:

```powershell
.\native\run-camera.ps1 -Camera 0
.\native\run-camera.ps1 -InputVideo .\sample.mp4
.\native\run-camera.ps1 -Camera 0 -Headless -MaxFrames 300 `
  -OutputJsonl .\outputs\camera-session.jsonl
```

Önizlemede yüz kutusu, `track_id`, temel duygu ve seyreltilmiş yoğun yüz noktaları
gösterilir. JSONL şema sürümü `2`; her yüz kaydında 478 normalize `(x,y,z)` noktası
ve adlandırılmış 52 blendshape değeri bulunur.

Varsayılan yüz modeli `assets/face_detection_yunet_2026may.onnx` dosyasıdır.
Model OpenCV Zoo'nun MIT lisanslı YuNet modelidir. `faces` alanında kutu, güven
skoru, takip kimliği ve gözler/burun/ağız köşelerinden oluşan beş anahtar nokta
bulunur. Kimlik bazlı olasılıklar EMA ile yumuşatılır.

OpenCV Zoo MobileFaceNet modeli `neutral`, `happy`, `sad`, `angry`, `fear`,
`disgust` ve `surprise` olasılıklarını üretir. `stress`, `lie` ve `truth` henüz
eğitilmiş bir modele bağlı olmadığı için JSON'a tahmin olarak yazılmaz.
`valid_for_employment_decision` her zaman `false` kalır.

Native doğrulama artık dört test içerir: C ABI/kalite smoke testi, çoklu yüz takip
testi, gerçek ONNX dosyalarıyla yüz + duygu entegrasyon testi ve MediaPipe C API
üzerinden 478 landmark + 52 blendshape entegrasyon testi.

Native MediaPipe katmanı `.venv` içindeki resmî `libmediapipe.dll` dosyasını çalışma
anında yükler. Böylece ana C++ DLL, Python yorumlayıcısını çalıştırmadan doğrudan
MediaPipe C API kullanır. Varsayılan yollar:

```text
.venv/Lib/site-packages/mediapipe/tasks/c/libmediapipe.dll
assets/face_landmarker.task
```
