# ResearchRadar PostgreSQL Database

ResearchRadar projesinin PostgreSQL veri tabanı altyapısı ve FastAPI entegrasyonu.

Bu altyapı, mevcut V5 verilerini koruyarak V6, V7 ve V8 model verilerinin PostgreSQL üzerinde saklanmasını ve aktif API servisleri tarafından kullanılmasını sağlar.

## 1. Gereksinimler

- PostgreSQL 17
- Python 3.13
- Psycopg 3
- python-dotenv
- Projenin gerekli CSV veri dosyaları
- Projenin mevcut model dosyaları

Python bağımlılıklarını yüklemek için proje ana klasöründen:

```powershell
python -m pip install -r requirements.txt
```

## 2. Veri tabanı dosyaları

| Dosya | Açıklama |
| --- | --- |
| `schema.sql` | Orijinal V5 veri tabanı şeması |
| `import_data.py` | V5 konu, yayın ve skor verilerinin aktarılması |
| `import_works.py` | V5 makale verilerinin aktarılması |
| `validation_queries.sql` | V5 veri doğrulama sorguları |
| `migration_v6_v8.sql` | Güncel V6, V7 ve V8 veri tabanı şeması |
| `import_data_v6_v8.py` | Güncel CSV verilerinin PostgreSQL'e aktarılması |
| `test_connection.py` | PostgreSQL bağlantı testi |
| `validate_postgresql.py` | CSV ve PostgreSQL verilerinin karşılaştırılması |

FastAPI bağlantı dosyaları:

- `src/api/database.py`
- `src/api/repository.py`

## 3. Veri tabanı oluşturma

PostgreSQL üzerinde `researchradar` adlı bir veri tabanı oluşturun.

PowerShell üzerinden:

```powershell
& "C:\Program Files\PostgreSQL\17\bin\psql.exe" -U postgres -h localhost -p 5432 -d postgres -c "CREATE DATABASE researchradar;"
```

Bu işlem pgAdmin üzerinden de gerçekleştirilebilir.

Mevcut bir ResearchRadar veri tabanı veya V5 yedeği varsa yeniden veri tabanı oluşturmak yerine mevcut veri tabanı kullanılabilir.

Migration işleminden önce mevcut veri tabanının yedeğinin alınması önerilir.

## 4. Ortam değişkenleri

Proje ana klasöründe bulunan `.env.example` dosyasını örnek alarak `.env` dosyasını oluşturun.

```dotenv
OPENALEX_API_KEY=your_key

DB_HOST=localhost
DB_PORT=5432
DB_NAME=researchradar
DB_USER=postgres
DB_PASSWORD=your_database_password
```

Veri tabanı şifresini kendi PostgreSQL kurulumunuza göre düzenleyin.

Gerçek şifreler ve API anahtarları kaynak kod içerisinde saklanmamalıdır.

`.env` dosyası GitHub'a gönderilmemelidir.

## 5. V5 temel tablolarının oluşturulması

Yeni ve boş bir veri tabanı kullanılıyorsa öncelikle orijinal V5 şemasını oluşturun.

Proje ana klasöründen:

```powershell
& "C:\Program Files\PostgreSQL\17\bin\psql.exe" -U postgres -h localhost -p 5432 -d researchradar -v ON_ERROR_STOP=1 -f "database/schema.sql"
```

Bu komut dört temel tabloyu oluşturur:

- topics
- topic_year_counts
- works
- topic_year_scores

V5 yedeği geri yüklenmişse ve tablolar mevcutsa bu adımın tekrar uygulanması gerekmez.

## 6. V5 veri aktarımı

Bu bölüm, orijinal V5 veri tabanının sıfırdan kurulması gerektiğinde uygulanır.

### Gerekli CSV dosyaları

Küçük CSV dosyaları `data/samples/` altındadır:

- topic_candidates_500.csv
- topic_year_counts_500.csv
- topic_year_scores_v2_500.csv

Büyük makale dosyası proje sorumlusundan temin edilmelidir:

- work_details_500_topics_n30_cleaned.csv

Bu dosya `data/processed/` altına yerleştirilmelidir.

### Aktarım komutları

Önce konu, konu-yıl ve skor verilerini aktarın:

```powershell
python database/import_data.py
```

Ardından makaleleri aktarın:

```powershell
python database/import_works.py
```

Orijinal V5 aktarım scriptleri PostgreSQL şifresini çalışma sırasında ister.

Aktarımlar UPSERT kullandığı için aynı anahtara sahip kayıtlar tekrar eklenmez.

Yeni veri setleri için `import_data.py` dosyasının `--topics`, `--counts` ve `--scores` parametreleri kullanılabilir.

Makaleler için `import_works.py` dosyasındaki `CSV_PATH` ayarı gerekli durumlarda düzenlenebilir.

UPSERT mevcut kayıtları günceller ancak yeni CSV dosyasından kaldırılmış eski kayıtları otomatik olarak silmez.

### V5 doğrulama

```powershell
& "C:\Program Files\PostgreSQL\17\bin\psql.exe" -U postgres -h localhost -p 5432 -d researchradar -v ON_ERROR_STOP=1 -f "database/validation_queries.sql"
```

## 7. V6, V7 ve V8 veri tabanı migration işlemi

Mevcut V5 veri tabanını güncel ResearchRadar veri yapısına uyarlamak için aşağıdaki migration dosyasını çalıştırın:

```powershell
& "C:\Program Files\PostgreSQL\17\bin\psql.exe" -U postgres -h localhost -p 5432 -d researchradar -v ON_ERROR_STOP=1 -f "database/migration_v6_v8.sql"
```

Bu işlem pgAdmin Query Tool üzerinden SQL dosyası açılarak da gerçekleştirilebilir.

Migration işlemi güncel Topic, Keyword, yıllık yayın, atıf, model özellikleri ve tahmin verileri için gerekli tablo yapılarını hazırlar.

Mevcut V5 makale ve skor verileri korunur.

## 8. Güncel veri tabanı yapısı

| Tablo | Açıklama |
| --- | --- |
| `topics` | Araştırma konuları |
| `topic_year_counts` | Konuların yıllık yayın sayıları |
| `topic_year_features` | Konuların yıllık model özellikleri |
| `topic_year_citations` | Konuların atıf özellikleri |
| `topic_predictions_v6` | V6 model tahminleri |
| `keywords` | Araştırma anahtar kelimeleri |
| `keyword_year_counts` | Anahtar kelimelerin yıllık yayın sayıları |
| `keyword_year_features` | Anahtar kelime model ve atıf özellikleri |
| `keyword_predictions_v7` | V7 model tahminleri |
| `keyword_predictions_v8` | V8 model tahminleri |
| `works` | V5 makale kayıtları |
| `topic_year_scores` | V5 geçmiş skor kayıtları |

Tablolarda veri bütünlüğünü sağlamak amacıyla Primary Key, Foreign Key ve Index yapıları kullanılmaktadır.

Orijinal V5 konu-yıl verileri `legacy_v5.topic_year_counts` tablosunda korunmaktadır.

## 9. PostgreSQL bağlantı testi

Migration ve ortam değişkenleri yapılandırıldıktan sonra proje ana klasöründen:

```powershell
python database/test_connection.py
```

Bağlantı başarısız olursa aşağıdaki ayarları kontrol edin:

- PostgreSQL servisinin çalışması
- Veri tabanı adı
- Kullanıcı adı
- PostgreSQL şifresi
- Host ve port bilgileri
- `.env` dosyasının doğru konumda bulunması

## 10. Güncel verilerin PostgreSQL'e aktarılması

V6, V7 ve V8 için gerekli CSV dosyalarının ilgili `data/samples/` ve `data/processed/` klasörlerinde bulunması gerekir.

Aktarım scripti tarafından kullanılan dosya yolları `database/import_data_v6_v8.py` içerisinde tanımlanmıştır.

Büyük ve Git tarafından takip edilmeyen veri dosyaları proje sorumlusundan temin edilmelidir.

Migration işlemi tamamlandıktan sonra:

```powershell
python database/import_data_v6_v8.py
```

Bu script aşağıdaki veri gruplarını PostgreSQL'e aktarır:

- Topic katalog verileri
- Topic yıllık yayın sayıları
- Topic model özellikleri
- Topic atıf özellikleri
- V6 tahminleri
- Keyword katalog verileri
- Keyword yıllık yayın sayıları
- Keyword model ve atıf özellikleri
- V7 tahminleri
- V8 tahminleri

Aktarım işlemlerinde UPSERT ve transaction yapıları kullanılmaktadır.

Aynı anahtara sahip kayıtlar güncellenir; CSV dosyasından kaldırılmış kayıtlar otomatik olarak silinmez.

## 11. Veri doğrulama

Aktarım tamamlandıktan sonra aşağıdaki scripti çalıştırın:

```powershell
python database/validate_postgresql.py
```

Bu script CSV dosyaları ile PostgreSQL tablolarındaki karşılaştırılabilir verileri kontrol eder.

Yerel entegrasyon çalışmasında 11 veri karşılaştırmasının tamamı başarılı olmuştur.

## 12. Doğrulanmış kayıt sayıları

PostgreSQL entegrasyonu tamamlandıktan sonra yerel veri tabanında aşağıdaki kayıt sayıları doğrulanmıştır.

| Tablo | Kayıt sayısı |
| --- | ---: |
| topics | 1.500 |
| topic_year_counts | 15.000 |
| topic_year_features | 15.000 |
| topic_year_citations | 10.500 |
| topic_predictions_v6 | 1.500 |
| keywords | 401 |
| keyword_year_counts | 4.010 |
| keyword_year_features | 2.322 |
| keyword_predictions_v7 | 335 |
| keyword_predictions_v8 | 335 |
| works | 119.229 |
| topic_year_scores | 5.000 |

Bu kayıt sayıları entegrasyon sırasında kullanılan veri setlerine aittir. Yeni veri setleriyle değişebilir.

### Korunan V5 verileri

- 500 konuluk orijinal veri seti
- 5.000 geçmiş konu-yıl kaydı
- 119.229 benzersiz makale
- 5.000 skor tablosu satırı
- 3.488 hesaplanmış Emergence Score
- 1.512 NULL Emergence Score

2016-2018 yıllarında hesaplanmış Emergence Score yoktur.

Eksik skorlar 0 yerine NULL olarak saklanmaktadır.

Gerçek yıllık yayın sayıları `topic_year_counts` tablosundan alınmalıdır. Örneklenmiş `works` tablosundan hesaplanmamalıdır.

## 13. FastAPI entegrasyonu

PostgreSQL bağlantısı Psycopg 3 kullanılarak gerçekleştirilmiştir.

### Bağlantı yönetimi

`src/api/database.py`:

- `.env` dosyasından bağlantı ayarlarının okunması
- PostgreSQL bağlantısının oluşturulması
- Sorgu sonuçlarının sözlük yapısında alınması
- Bağlantıların güvenli şekilde kapatılması

### Repository yapısı

`src/api/repository.py`:

- Tekrar kullanılabilir SQL sorguları
- Topic verilerinin alınması
- Yıllık yayın bilgilerinin alınması
- Skor verilerinin alınması
- Ortak veri tabanı erişim fonksiyonları

### Güncellenen servisler

- `src/api/main.py`
- `src/api/v6_predictions.py`
- `src/api/v7_keyword_predictions.py`
- `src/api/v8_keyword_predictions.py`
- `src/api/research_search_bridge.py`
- `src/ingestion/dynamic_topic_research.py`
- `src/ingestion/researchradar_new_topic_v6.py`

Aktif servislerdeki temel CSV okuma işlemleri PostgreSQL sorgularına dönüştürülmüştür.

Mevcut model eğitim algoritmaları, tahmin eşikleri, model dosyaları ve frontend kodları korunmuştur.

## 14. Uygulamanın çalıştırılması

PostgreSQL servisinin çalıştığından ve gerekli verilerin aktarıldığından emin olun.

Backend:

```powershell
python -m uvicorn src.api.main:app --reload
```

API adresi:

http://127.0.0.1:8000

Swagger dokümantasyonu:

http://127.0.0.1:8000/docs

Frontend için ayrı bir terminal açın:

```powershell
cd frontend
npm ci
npm run dev
```

Dashboard:

http://localhost:5173

## 15. Model ve yerel veri bağımlılıkları

PostgreSQL entegrasyonu, projenin tüm yerel veri ve model dosyası bağımlılıklarını ortadan kaldırmaz.

Aşağıdaki yapılar korunmuştur:

- Model eğitim veri setleri
- Kaydedilmiş joblib model dosyaları
- V6 ve V7 SHAP özellik hazırlama işlemleri
- V6 atıf uyumluluk doğrulaması
- OpenAlex ham veri örneklemleri
- Canlı OpenAlex API sorguları

Dinamik V6 tahminleri için gerekli geçmiş makale örneklemleri aşağıdaki klasörde bulunmalıdır:

```text
data/raw/work_details_v6/sample_100/
```

Bu klasör GitHub üzerinden gelmeyebilir. Gerekli dosyalar proje sorumlusundan temin edilmelidir.

V6 atıf uyumluluğunu kontrol etmek için:

```powershell
python -m src.ingestion.researchradar_new_topic_v6 --self-test
```

Model eğitim ve açıklama algoritmalarında gereksiz değişiklik yapılmaması amacıyla seçili CSV bağımlılıkları korunmuştur.

## 16. Test sonuçları

| Test | Sonuç |
| --- | --- |
| PostgreSQL bağlantı testi | Başarılı |
| CSV ve PostgreSQL veri karşılaştırması | 11/11 başarılı |
| Backend otomatik testleri | 15/15 başarılı |
| Frontend production build | Başarılı |
| V6 atıf uyumluluğu | 35 konu, 0 uyumsuzluk |
| V6 kayıtlı Topic tahminleri | Test edilen örneklerde başarılı |
| V7 kayıtlı Keyword tahminleri | Test edilen örneklerde başarılı |
| V8 kayıtlı Keyword tahminleri | Test edilen örneklerde başarılı |
| Dinamik V6 Topic tahminleri | Test edilen örneklerde başarılı |
| Dinamik V8 Keyword tahminleri | Test edilen örneklerde başarılı |
| SHAP açıklamaları | Test edilen örneklerde başarılı |
| Frontend araştırma ve tahmin işlemleri | Test edilen örneklerde başarılı |

Backend otomatik testleri:

```powershell
python -m pytest tests/ -q
```

Frontend derleme testi:

```powershell
cd frontend
npm run build
```

## 17. Bilinen sınırlamalar ve uyumluluk notları

- Bazı SHAP ve model özellik hazırlama işlemleri mevcut CSV dosyalarına bağımlıdır.
- Model eğitim ve değerlendirme algoritmaları değiştirilmemiştir.
- Canlı OpenAlex sorgularındaki yayın sayıları geçmiş veri setlerinden farklılık gösterebilir.
- Yerel test ortamındaki bazı ML kütüphane sürümleri `requirements.txt` dosyasındaki sürümlerden farklıdır.
- Scikit-learn model yükleme sırasında sürüm uyumluluğu uyarısı gözlemlenmiştir.
- SHAP açıklamaları mevcut Python TreeSHAP alternatif hesaplama yöntemiyle başarıyla çalışmıştır.
- Genel pytest komutu, bağımsız OpenAlex kontrol scriptini de test olarak algılayabilmektedir. Bu nedenle `tests/` klasörü açıkça belirtilmelidir.
- Frontend derlemesinde JavaScript paket boyutu uyarısı bulunmaktadır.
- NPM bağımlılık güvenlik uyarıları PostgreSQL entegrasyonunun kapsamı dışında bırakılmıştır.
- Eski CSV tabanlı API ile yeni PostgreSQL tabanlı API arasında kapsamlı çıktı eşitliği testi henüz tamamlanmamıştır.
- Sıfırdan farklı bir bilgisayarda kurulum ve dağıtım doğrulaması henüz gerçekleştirilmemiştir.
- Aktarımın tekrar çalıştırılması ve SQL sorgu performansı için kapsamlı ek testler henüz yapılmamıştır.

Bu sınırlamalar mevcut PostgreSQL entegrasyonunun test edilen işlevlerinin çalışmasına engel olmamıştır.

## 18. Güvenlik

Aşağıdaki dosya ve bilgileri GitHub'a göndermeyin:

- PostgreSQL şifreleri
- OpenAlex API anahtarları
- `.env` dosyası
- PostgreSQL yedek dosyaları
- Büyük ham makale dosyaları
- Git tarafından takip edilmemesi gereken büyük CSV dosyaları
- Python sanal ortam klasörleri
- Geçici dosyalar

Bağlantı bilgileri ortam değişkenleri üzerinden yönetilmelidir.

Güvenilmeyen kaynaklardan alınmış joblib veya pickle model dosyaları yüklenmemelidir.

Mevcut veri tabanına migration uygulanmadan önce yedek alınması önerilir.