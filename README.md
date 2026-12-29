# Contrastive Ensembles

Kolektif Öğrenme 2026/1 dersi, proje. Türkçe bir embedding modeli, aynı pozitif/negatif çift veri kümesinin konulara ayrılmış alt kümeleriyle (uzmanlar) ve tamamıyla (tüm veri modeli) fine-tune edilmiş; uzmanları birleştirme (ensemble) yöntemleri tüm veri modeliyle karşılaştırılmıştır.

## Veri ve model

- Base model: [ytu-ce-cosmos/modernbert-tr-embed](https://huggingface.co/ytu-ce-cosmos/modernbert-tr-embed)
- Veri kümesi: [alibayram/doktorsitesi](https://huggingface.co/datasets/alibayram/doktorsitesi) (187.632 satır; temizlik sonrası 83.598)
- Konular: kadın hastalıkları ve doğum, çocuk sağlığı ve hastalıkları, nefroloji (dahiliye), ortopedi ve travmatoloji
- Konu başına 3000 train, 250 validation ve 250 test sorusu; test corpus'u 3000 cevap
- Hard negative'ler: aynı konudaki cevaplar arasından, base modelin sıralamasında 6-30. sıralar

Veri kümesi erişim onayı gerektirdiği ve sağlık soruları içerdiği için soru ve cevap metinleri bu depoda paylaşılmamıştır.

## Yöntem

Eğitim: `CachedMultipleNegativesRankingLoss`, 3 epoch, batch size 64, learning rate 2e-5, max. 256 token, seed 42/43/44.

| Yöntem | Açıklama |
|---|---|
| Uzman | Yalnızca bir konunun 3000 triplet'iyle eğitilen model |
| Tüm veri | Dört konunun 12.000 triplet'iyle eğitilen model |
| Score averaging | Dört uzmanın cosine similarity skorlarının ortalaması |
| Routing | Sorunun, konu sınıflandırıcısının seçtiği uzmana gönderilmesi |
| Weight averaging | Uzman ağırlıklarının tek modelde ortalaması |
| Scaled weight averaging | Ortalama ağırlık farkının validation'da seçilen katsayıyla (0,8) uygulanması |

## Sonuçlar

1000 test sorusu, üç seed ortalaması ± standart sapma. Fark sütunu, tüm veri modeli ile yöntem arasındaki nDCG@10 farkı ve paired bootstrap %95 güven aralığıdır.

| Yöntem | nDCG@10 | MRR@10 | Recall@10 | Fark |
|---|---|---|---|---|
| Base model | 0,2921 | 0,2533 | 0,4180 | - |
| Uzman: kadın doğum | 0,4020 ± 0,0037 | 0,3556 | 0,5503 | 0,0661 [0,0500, 0,0823] |
| Uzman: çocuk sağlığı | 0,4010 ± 0,0021 | 0,3570 | 0,5423 | 0,0671 [0,0512, 0,0828] |
| Uzman: nefroloji | 0,4131 ± 0,0017 | 0,3644 | 0,5683 | 0,0551 [0,0395, 0,0704] |
| Uzman: ortopedi | 0,4062 ± 0,0008 | 0,3581 | 0,5600 | 0,0620 [0,0464, 0,0776] |
| Scaled weight averaging | 0,4319 ± 0,0008 | 0,3825 | 0,5903 | 0,0362 [0,0211, 0,0507] |
| Routing | 0,4346 ± 0,0025 | 0,3854 | 0,5913 | 0,0335 [0,0199, 0,0471] |
| Weight averaging | 0,4357 ± 0,0020 | 0,3870 | 0,5920 | 0,0324 [0,0185, 0,0459] |
| Score averaging | 0,4465 ± 0,0035 | 0,3965 | 0,6063 | 0,0216 [0,0080, 0,0347] |
| Tüm veri | 0,4681 ± 0,0044 | 0,4162 | 0,6340 | - |

Kontrol deneyi: aynı triplet'ler konuya göre değil rastgele dörde bölündüğünde (nDCG@10).

| | Konuya göre | Rastgele | Rastgele - konu |
|---|---|---|---|
| Tek model (4 modelin ortalaması) | 0,4056 | 0,4204 | 0,0148 [0,0076, 0,0220] |
| Weight averaging | 0,4357 | 0,4253 | -0,0104 [-0,0183, -0,0026] |
| Score averaging | 0,4465 | 0,4282 | -0,0183 [-0,0265, -0,0099] |

## Çalıştırma

1. Veri kümesinin sayfasında erişim koşullarını kabul edin ve "Read" yetkili bir Hugging Face token'ı alın.
2. `contrastive_ensembles.ipynb` dosyasını Google Colab'de T4 GPU ile açın ve hücreleri sırayla çalıştırın.

Modeller ve sonuçlar Google Drive'da `contrastive_ensembles` klasörüne kaydedilir (27 model). Eğitimler T4 üzerinde seed başına yaklaşık 2 saat sürer. 

## Dosyalar

- `contrastive_ensembles.ipynb`: veri hazırlama, eğitim, birleştirme ve değerlendirme
- `sonuclar/sonuclar_tum_seedler.csv`: seed, yöntem ve konu bazında metrikler
- `sonuclar/soru_bazli_ndcg.csv`: test sorusu bazında nDCG@10
- `sonuclar/rastgele_soru_ndcg.csv`: rastgele bölme deneyinin soru bazlı nDCG@10 değerleri

Dosyalarda `skor_ort` score averaging, `yonlendirme` routing, `agirlik_ort` weight averaging, `agirlik_olcekli` scaled weight averaging'dir.
