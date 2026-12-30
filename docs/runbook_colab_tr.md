# Revizyon çalıştırma rehberi (roadmap 1–10 + bölüm 3)

Bu paket, CCPE retinden sonra hazırlanan roadmap'teki analizleri çalıştırır.
**Mevcut sonuçların hiçbirine dokunmaz:**
- Yeni çıktılar `results/xai_rev/` altına yazılır.
- Pipeline'a yalnızca yeni dosyalar eklenir. Yeni kat ve LLM çıktıları da bunlara dahildir.
- Bütün betikler kaldığı yerden devam eder. LLM çağrıları cache'lenir.

## 0. Kurulum (Colab)

1. Bu zip'teki dosyaları Drive'daki `xai_tsc` klasörüne kopyala. Üç dosya güncellendi; değişiklikler geriye dönük uyumlu:
   - `xai_config.py`: kat, LLM, judge ve veri seti seçimi ortam değişkeninden okunuyor.
   - `data_io.py`: veri seti listesi role göre süzülüyor.
   - `ucr_semantics.py`: 23 yeni veri seti eklendi, rolleri `ext`.

   Ortam değişkeni verilmezse her şey eskisi gibi çalışır.
2. API anahtarlarını tanımla:
   ```python
   import os
   os.environ["GROQ_API_KEY"] = "..."     # GPT-OSS-120B, Llama 8B/70B
   os.environ["OPENAI_API_KEY"] = "..."   # GPT-4o-mini (judge)
   os.environ["MISTRAL_API_KEY"] = "..."  # ikinci judge; yoksa REV_SIM_JUDGE2=0
   %cd /content/drive/MyDrive/xai_tsc     # klasörün yolu farklıysa düzelt
   ```
3. Qwen için Ollama'yı ilk turdaki gibi başlat. Qwen yalnızca 1. ve 3. adımda (ek katlar) gerekiyor.

**Groq limiti:** Ücretsiz katmanda günlük istek sınırı düşük. Toplam yaklaşık 20 bin GPT-OSS çağrısı gerekiyor; Developer katmanı birkaç dolara bunu bir günde bitirir. Limit dolarsa betik durur. Ertesi gün aynı komutla devam edersin, yapılmış çağrılar tekrar ödenmez.

## A. LLM gerektirmeyenler (hemen çalıştırılabilir)

| # | Komut | Roadmap |
|---|---|---|
| A1 | `!python rev_template_baseline.py` sonra `!python stage6_explanation_eval.py` | §3 template baseline (judge ≈1.250 GPT-4o-mini çağrısı) |
| A2 | `!python rev_select_attribution.py` | §3 seçim/değerlendirme döngüselliği |
| A3 | `!python rev_region_fills.py` | #2 dört doldurma (NUN dahil) + #7 100 rastgele set (CPU, birkaç saat) |
| A4 | `!python rev_metric_robustness.py` | #7 10/40 segment, insertion, tek segment |
| A5 | `!python rev_shapelet_stability.py alpha` | #8 ridge alpha |
| A6 | `!python rev_claims.py tol` | #5 tolerans 0.1 / 0.25 / 0.5 |
| A7 | `!python rev_claims.py kit` | #5 etiketleme seti |

**A7 için:** `results/xai_rev/claims/annotate_A.xlsx` ve `annotate_B.xlsx` dosyalarını iki kişi ayrı ayrı doldurur. Her satırda resim ve iddia var; "label" sütununa 1 (doğru), 0 (yanlış) ya da boş yazılır. Etiketleyenler `claims_key.csv` dosyasını görmemeli. Doldurulunca `!python rev_claims.py kappa` çalıştır.

## B. LLM gerektirenler

| # | Komut | Roadmap |
|---|---|---|
| B1 | `!XAI_LLMS=llama3.1-8b-groq,llama3.3-70b python run_all.py 5 6` | #9 Llama 8B ve 70B (aynı aile, aynı Groq altyapısı) |
| B2 | `!python rev_ablation_explain.py` sonra `!python rev_eval.py ablation` | #3 kanıt ablasyonu + RDST shapelet kanıtı kolu |
| B3 | `!python rev_simulatability.py` | #4 LAS, prototipsiz açıklama, ikinci judge |
| B4 | `!python rev_downsample_explain.py` sonra `!python rev_eval.py downsample` | #6 32 / 128 / tam çözünürlük (GPT-OSS) |

- **B2:** Maliyeti düşürmek için `XAI_LLMS=gpt-oss-120b` ile tek modelde çalıştırılabilir.
- **B3:** B1'den sonra çalıştır ki Llama açıklamaları da dahil olsun.

## C. Ek katlar (#1)

```
!XAI_EXPLAIN_FOLDS=0,1,2,3,4 python rev_train_extra_folds.py
!XAI_EXPLAIN_FOLDS=0,1,2,3,4 python run_all.py 2 3 4 5 6
!python rev_template_baseline.py && python stage6_explanation_eval.py
!XAI_EXPLAIN_FOLDS=0,1,2,3,4 python rev_shapelet_stability.py resamples
```

- **Maliyet:** Her ek kat yaklaşık 5.000 açıklayıcı (622 örnek × 4 koşul × 2 LLM) ve 6.200 judge çağrısı demek. Zaman dar kalırsa `0,1,2` ile başla, sonra 3 ve 4'ü ekle.
- **Llama'yı da katlarda istersen:** `XAI_LLMS=qwen2.5-7b,gpt-oss-120b,llama3.1-8b-groq,llama3.3-70b`.

## D. Genişletilmiş veri setleri (#10)

```
!python download_ucr.py
!XAI_DATASETS=ext_only XAI_N_FOLDS=10 python run_all.py 1 2 3 4 5 6
!python rev_template_baseline.py && python stage6_explanation_eval.py
```

- **Yeni setler:** Problem türlerine göre seçilmiş 23 veri seti; toplam 45 eder. Aralarında uzun seriler de var: 1.000–2.000 nokta, 64 noktalık sıkıştırmayı zorlamak için.
- **Resample sayısı:** Yeni setlerde 10 resample kullanılıyor. İstersen `XAI_N_FOLDS=30` yap; RDST büyük setlerde yavaş.

## E. Tablolar

```
!python rev_stats.py
```

Tablolar `results/xai_rev/tables/` altına yazılır. Bütün testler **veri seti düzeyinde** yapılır: iki sınıflandırıcının ortalaması alınır, Wilcoxon testi, Holm düzeltmesi, rank-biserial etki büyüklüğü ve bootstrap güven aralığı raporlanır.

Bitince haber ver, `results/xai_rev` klasörünü Drive'dan alıp makaleye işlerim.

## Kod testi

Bütün betikler sentetik veriyle ve sahte LLM'le uçtan uca denendi: `XAI_SMOKE=1`, katlar 0–2.
