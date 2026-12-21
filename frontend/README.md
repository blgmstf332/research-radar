# ResearchRadar frontend

ResearchRadar'ın React + TypeScript + Tailwind CSS arayüzü. Verileri FastAPI sunucusundan okur.

## Çalıştırma

Node.js 20.19+ veya 22+ gerekir. Önce proje ana klasöründe backend'i başlatın (kurulum: [ana README](../README.md)):

```powershell
python -m uvicorn src.api.main:app --reload --port 8000
```

Ardından ikinci bir terminalde:

```powershell
cd frontend
npm ci
npm run dev
```

Arayüz: http://127.0.0.1:5173

Geliştirme sunucusu `/api/...` isteklerini `http://127.0.0.1:8000` adresine yönlendirir.

## Veri kaynakları

- Konu sıralaması (V6), `public/radar-v6.json` dosyasından okunur. V6 tahminleri yenilenirse bu dosya da güncellenmelidir.
- Anahtar kelime sıralaması (V8), yükselen listeleri ve konu ayrıntıları API'den gelir.

V6 ve V8 farklı hedefleri tahmin eder; skorları birbiriyle karşılaştırılmaz. Skorlar olasılık değildir.

## Üretim derlemesi

`npm run build` çıktıyı `dist/` klasörüne yazar. Yayında `/api` için bir reverse proxy gerekir. OpenAlex API anahtarı yalnızca backend tarafında tutulmalıdır.
