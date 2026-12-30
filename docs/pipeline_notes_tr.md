# Evidence-grounded LLM explanations for UCR time series classification

Stage'li deney pipeline'ı. Yapı `stage1_baseline.py` ile aynı: her stage tek başına çalışır, çıktısını `results/xai/stageN_*` altına yazar, yarıda kalırsa kaldığı yerden devam eder.

## Ana fikir (makalenin tezi)

LLM **sınıflandırıcı değil, açıklayıcı** olarak kullanılıyor. Tahmini güçlü bir TSC modeli veriyor. LLM'e ham seri yerine **modelden ve veriden hesaplanmış, doğrulanabilir kanıt** veriliyor. Sonra açıklamanın ne kadar *faithful* ve *doğru* olduğu otomatik ölçülüyor.

```
seri ──► güçlü TSC modeli ──► tahmin
            │
            ├─► attribution (shapelet / occlusion / IG)      Stage 2
            │      └─► faithful mı? (deletion, random'a karşı) Stage 3
            ├─► yapısal kanıt (bölgeler, prototipler, NUN,     Stage 4
            │   RDST shapelet'leri)
            └─► LLM açıklaması, 4 koşulda                       Stage 5
                   └─► iddia doğruluğu, bölge faithfulness'ı,  Stage 6
                       IoU, simulatability
```

## Araştırma soruları ↔ stage'ler

| RQ | Soru | Stage | Çıktı |
|---|---|---|---|
| RQ1 | Açıklanan model güçlü mü? Glass-box RDST, MiniROCKET'a ne kadar yakın? | 1 | T1 |
| RQ2 | Hangi attribution gerçekten modelin kararını yansıtıyor? | 2–3 | T2, F1 |
| RQ3 | LLM'i yapısal kanıta dayandırmak açıklamayı daha faithful ve doğru yapıyor mu? (raw → attr → evidence) | 5–6 | T3 |
| RQ4 | LLM kanıtı gerçekten kullanıyor mu, yoksa her girdiye makul görünen metin mi yazıyor? (evidence vs **evidence_random**) | 5–6 | T3 |
| RQ5 | Açıklama, modelin davranışını, özellikle **hatalarını**, tahmin etmeye yardım ediyor mu? | 6 | T3, T4 |

RQ4'teki `evidence_random` kontrolü makalenin en güçlü kısmı. Yapısı gerçek kanıtla aynı, ama bölgeleri rastgele attribution'dan geliyor. Metrikler iki koşulda aynı çıkarsa LLM kanıta dayanmıyor demektir. Literatürdeki çoğu çalışmada bu kontrol yok.

## Modeller ve neden bunlar

- **RDST** (Random Dilated Shapelet Transform + RidgeCV), ana model. Accuracy'si ROCKET ailesine yakın ve **glass-box**. Tahmin (runner-up sınıfa göre margin) shapelet başına katkılara **tam olarak** ayrışıyor. `models.RDSTModel.shapelet_contributions` bu ayrışımı yapıyor; toplamın gerçek margin'e eşit olduğu ikili ve çok sınıflı veride test edildi. Her shapelet'in zamanda nereye oturduğu (başlangıç + k·dilation) biliniyor, yani kanıt zaman eksenine bağlı.
- **MiniROCKET**, güçlü black-box referans. Senin sktime pipeline'ın import edilebiliyorsa o kullanılıyor, yoksa aeon'unki.
- **TCN**, senin Keras modelin (import edilemezse küçük bir FCN). Türevlenebilir olduğu için Integrated Gradients burada kullanılabiliyor.

## Değerlendirme metrikleri

**Stage 3, attribution faithfulness:** segment düzeyinde MoRF/LeRF deletion eğrileri, AOPC ve ABPC. Her yöntem **random attribution**'ı geçmek zorunda. Silinen bölge üç şekilde doldurulabiliyor: `interp`, `mean`, `noise`. Varsayılan `interp`, çünkü sıfırla doldurmak dağılım dışı sıçramalar yaratıyor.

**Stage 6, açıklama kalitesi:**

- `claim_accuracy` / `claims_false`: LLM'in tipli iddiaları ("rising", "peak", "above_runner_up_prototype", …) gerçek seri ve prototiplerle programatik olarak kontrol ediliyor. Yanlış iddia, halüsinasyon demek.
- `faith_gain`, `faith_percentile`, `flip`: LLM'in "önemli" dediği bölgeler silindiğinde modelin skoru ne kadar düşüyor? Aynı toplam uzunluktaki rastgele bölgelerle karşılaştırılıyor; 0.5 percentile şans düzeyi.
- `iou_attr`: LLM'in seçtiği bölgelerin attribution'ın en güçlü bölgeleriyle örtüşmesi.
- `sim_gain` (simulatability): Judge LLM'e seri, sınıf prototipleri ve **sınıf adları maskelenmiş** açıklama veriliyor; modelin hangi sınıfı tahmin ettiğini bulması isteniyor. Açıklamasız judge'a göre kazanç ölçülüyor.
- `attribution_regions` satırları referans: kanıttaki bölgeleri birebir kopyalayan "mükemmel" bir LLM'in alacağı skor.

**Stage 7:** Testler (dataset, model) birimleri üzerinden yapılıyor: koşullar arasında Friedman, ikili karşılaştırmalarda Wilcoxon + Holm. Böylece çok örnekli veri setleri sonucu domine etmiyor.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `xai_config.py` | Tüm ayarlar (fold sayısı, modeller, LLM'ler, koşullar, metrik parametreleri) |
| `ucr_semantics.py` | Semantik UCR alt kümesi (22 veri seti) ve domain açıklamaları |
| `data_io.py` | Senin `prep_data` / `load_resample_indices` fonksiyonların; yoksa aeon + tsml tarzı resample |
| `models.py` | RDST / MiniROCKET / Keras wrapper'ları, ortak arayüz |
| `attribution.py` | shapelet, occlusion, IG, random; perturbation ve deletion eğrileri |
| `evidence.py` | Bölgeler, prototipler (medoid), nearest-unlike-neighbour, kanıt JSON'u |
| `prompts.py` | Açıklama ve judge prompt'ları, iddia şeması, etiket maskeleme |
| `llm_client.py` | anthropic / OpenAI-uyumlu (vLLM, Ollama) / dummy; disk cache |
| `explain_eval.py` | İddia doğrulama, bölge faithfulness'ı, IoU |
| `stage1_…` – `stage7_…` | Stage'ler |
| `run_all.py` | Stage'leri sırayla çalıştırır |

## Çalıştırma

Dosyaları proje klasörüne koy (`common.py`, `baseline_models.py`, `utils.py`, `experiment_minirocket_combos.py` ile aynı yere). Böylece senin loader'ların, resample'ların ve TCN'in kullanılır.

```bash
pip install aeon scikit-learn pandas scipy matplotlib   # + tensorflow (TCN için)
pip install openai        # Ollama / vLLM / OpenAI için
# pip install anthropic   # Claude için

# 1) Önce hızlı uçtan uca kontrol (2 veri seti, 3 fold, dummy LLM, ~2 dk):
XAI_SMOKE=1 python run_all.py

# 2) Gerçek koşu:
python run_all.py              # ya da tek tek: python stage1_classifiers.py ...
python run_all.py 5 6 7        # sadece LLM kısmını yeniden çalıştır
```

LLM ayarı `xai_config.LLMS` içinde. Varsayılan: Ollama üzerinde `qwen2.5:14b-instruct` (`ollama pull qwen2.5:14b-instruct`). Model boyutu ablation'ı için listeye birden fazla LLM eklenebilir. **Judge'ı (`JUDGE_LLM`) açıklayıcıdan farklı bir model yapmak iyi olur.**

Kaba maliyet: veri seti başına yaklaşık 15 örnek, 20 veri seti, 3 model ve 4 koşulla, LLM başına yaklaşık 3.600 açıklama çağrısı ve yaklaşık 4.500 judge çağrısı. Her şey cache'lendiği için tekrar koşmak bedava.

## Yapman gerekenler / dikkat

1. **`ucr_semantics.py` içindeki `label_map` alanları boş.** UCR sayfalarında hangi ham etiketin (1/2, -1/1) hangi fiziksel sınıf olduğu çoğu veri setinde yazmıyor. Ben tahmin etmedim. UCR briefing dokümanından veya veri setinin orijinal makalesinden doğrulayıp doldurursan açıklamalar "class 1" yerine "gun-draw" der. Metriklerin hiçbiri buna bağlı değil; sadece metnin okunabilirliği etkileniyor.
2. `DATASETS_OVERRIDE` ile önce 3–4 veri setiyle koş, prompt'ları ve açıklamaları `stage5_llm_explanations/*.jsonl` içinden gözle incele, sonra ölçekle.
3. `common.fit_eval` senin protokolündeki gibi test setini validation olarak alıyorsa (early stopping), bu TCN için geçerli; RDST ve MiniROCKET etkilenmiyor. Makalede belirtmek lazım.
4. Ridge sınıflandırıcıların olasılığı yok. `softmax(decision)` monoton bir skor, kalibre bir olasılık değil. Bu yüzden faithfulness'ta label flip oranı da raporlanıyor.
5. Deletion metrikleri occlusion'ı doğal olarak kayırır, çünkü occlusion aynı işlemi optimize ediyor. `EVIDENCE_ATTRIBUTION="auto"` kanıt bölgelerini Stage 3'te en faithful çıkan yönteme göre seçiyor; bu seçimi makalede açıkça yaz. RDST'nin shapelet listesi her durumda kanıta ekleniyor.
6. `sanity` rolündeki CBF ve TwoPatterns sentetik veriler; ayırt edici şekiller tasarım gereği biliniyor. Açıklamaların doğru yeri gösterip göstermediğini niteliksel olarak göstermek için iyi.

## Smoke test durumu

Bu ortamda GunPoint ve ItalyPowerDemand üzerinde tüm stage'ler dummy LLM ile uçtan uca çalıştı. TCN yerine fallback FCN kullanıldı; proje dosyaların burada yoktu. Gerçek bir LLM ile ve senin `common` / `baseline_models` modüllerinle henüz koşulmadı. İlk gerçek koşuda Stage 1 çıktısının `stage1_baseline.py` sonuçlarıyla (MiniROCKET accuracy'si) tutması, entegrasyonun doğru çalıştığının kontrolü olur.

## İlgili çalışmalar (yöntem seçimlerinin dayanağı)

- Guillaume et al. 2022, *Random Dilated Shapelet Transform*; Middlehurst et al. 2024, *Bake off redux* (RDST'nin 3 özelliği: min mesafe, konum, occurrence)
- Wen et al. ICLR 2025, *InterpGN* (shapelet tabanlı yorumlanabilir uzman ile DNN'in birleştirilmesi)
- Schlegel & Keim 2023, *A Deep Dive into Perturbations as Evaluation Technique for Time Series XAI*; Turbé et al., *InterpretTime*
- *XForecast* (2024) (doğal dil açıklamalarında faithfulness ve simulatability ayrımı); TSQueryBench 2026 (zaman serisi açıklamalarında LLM-as-judge)
- ReasonTSC, TableTime (LLM'i sınıflandırıcı olarak kullanan çalışmalar; bu çalışma onlardan konumlanma olarak ayrılıyor)

## Two explainers + independent judge (current setup)

`xai_config.py` → `LLMS = [qwen2.5-7b (local), llama3.3-70b (Groq, free)]`, `JUDGE_LLM = gpt-4o-mini`.
All presets are in `PRESETS`; keys are read from environment variables
(`GROQ_API_KEY`, `OPENAI_API_KEY`, …). Cached calls are never repeated, so a run
interrupted by a free-tier daily limit is simply started again later.

Stage 7 writes `T5_llm_comparison.csv` (explainers compared per condition and metric,
Wilcoxon over dataset–model units, Holm-corrected). Stage 8 (`stage8_figures.py`,
`figs_full.py`) draws the journal figure set: framework, accuracy scatter, deletion
curves with 95% CI, qualitative example, main results with bootstrap CI,
critical-difference diagrams, simulatability, per-dataset dumbbell, claim breakdown,
misclassified instances, significance heatmaps (PNG 300 dpi + PDF).
