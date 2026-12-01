# ResearchRadar Studio — React frontend

ResearchRadar için Vite + React + TypeScript + Tailwind tabanlı yeni arayüz. V5/V6/V7 modellerini değiştirmez; FastAPI'den okur.

## Gereksinimler
- Node.js 20.19+ veya 22+ (Vite 5 için Node 18+ yeterli; Node 20 önerilir).
- Python FastAPI sunucusu, `http://127.0.0.1:8000` üzerinde açık olmalı.

## Başlatma (Windows PowerShell)
```powershell
# 1. Proje ana klasöründe, FastAPI terminali:
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --reload --port 8000

# 2. İkinci terminal:
cd frontend
npm install
npm run dev
```

Tarayıcı: http://127.0.0.1:5173

Vite proxy sayesinde tarayıcı `/api/...` isteklerini `http://127.0.0.1:8000/...` adresine gönderir, CORS değişikliği gerekmez.

## Radar kaynakları
`public/radar-v6.json`, `data/processed/v6_experts_2026_with2024_candidate.csv` ile `data/samples/topic_candidates_1500.csv` birleştirilerek kurulum sırasında **gerçek veriden** oluşturulur. Model yenilenirse proje kökündeki kurulum dosyasını tekrar çalıştırarak listeyi güncelleyin. CSV'ler yoksa örnek skor oluşturulmaz, Radar açıkça boş görünür.

## Bilimsel sınırlamalar
- 2026 skorları kalibre edilmiş olasılık değildir ve gerçekleşen 2026 sonuçları olarak sunulmaz.
- V6 yalnızca Topic verileriyle, V7 yalnızca Keyword verileriyle kullanılır.
- Makale başlığı eşleşmeleri doğrudan ML modeline verilmez; sınıflandırılmış alternatifler sunulur.
- Yeni bir Keyword'e verilen dinamik V7 skorunun eğitim örneklemi dışında başarısı ayrıca doğrulanmamıştır.
- Yayın sayıları 2016–2025 dönemi verileridir.

## Üretim
`npm run build` ile `dist/` dizini oluşur. Üretimde `/api` reverse proxy yapılandırması gerekir. Frontend'de API anahtarı saklamayın; OpenAlex API anahtarı FastAPI tarafında kalmalı.
