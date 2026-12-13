# SHuBERT — Persian Dataset Training Starter

این Repository یک کیت مستقل برای آماده‌سازی داده و شروع Self-Supervised Pretraining / Continued Pretraining مدل SHuBERT روی ویدیوهای زبان اشاره شماست.

## اصل طراحی

- معماری رسمی SHuBERT دست‌کاری نمی‌شود.
- مدل رسمی، Task رسمی Fairseq و Objective چهار-Stream از مخزن اصلی دریافت می‌شوند.
- این پروژه فقط لایه سازگاری داده را اضافه می‌کند: ساخت پنجره‌ها، Manifest پنج‌ستونی، آموزش چهار K-means، تولید Pseudo-label و اعتبارسنجی.
- VTT برای Pretraining بدون‌ناظر استفاده نمی‌شود؛ VTT برای ساخت Manifest ترجمه در مرحله Downstream نگه داشته می‌شود.

**Paper:** Gueuwou et al., ACL 2025, SHuBERT.  
**Official code:** https://github.com/ShesterG/SHuBERT  
**Pinned upstream commit:** `cc1929326075bfbad7ad73159b2acf84356059bb`

## ساختار

```text
shubert_persian_starter/
├── configs/                  # smoke / local / paper-scale Fairseq configs
├── docs/                     # feature extraction و ترتیب آزمایش‌ها
├── scripts/                  # bootstrap، دانلود وزن، prepare و train
├── src/shubert_data/         # adapter دیتاست و ابزارهای K-means
├── templates/video_index.csv
└── tests/
```

## 1) نصب و دریافت کد رسمی

Linux + Conda پیشنهاد می‌شود:

```bash
unzip shubert_persian_starter.zip
cd shubert_persian_starter
bash scripts/bootstrap_official.sh
conda activate shubert_train_env
python -m pip install -r requirements-data.txt
```

این دستور مخزن رسمی SHuBERT را در `third_party/SHuBERT` روی Commit مشخص‌شده Clone می‌کند، محیط Conda رسمی را می‌سازد و Fairseq همان Repository را نصب می‌کند.

## 2) وزن‌های رسمی

```bash
bash scripts/download_weights.sh
```

وزن‌ها در `artifacts/shubert/official/` دریافت می‌شوند. لینک رسمی معرفی‌شده در README پروژه SHuBERT:
https://drive.google.com/drive/folders/1aOZEkENp2B-5sRq5F67dYsirnHwsFjKV

این پوشه شامل وزن SHuBERT و وزن‌های DINOv2 مخصوص Face و Hands است. نام دقیق فایل‌ها را بعد از دانلود بررسی کن؛ نام فایل‌ها را از پیش فرض نمی‌گیریم.

**توجه:** برای Pretraining از صفر، وزن SHuBERT لازم نیست؛ برای استخراج Featureهای Face/Hands وزن‌های DINOv2 لازم‌اند. برای ادامه آموزش از Checkpoint SHuBERT، ابتدا ساختار آن را بررسی کن. فقط Checkpoint کامل و سازگار Fairseq را به `SHUBERT_RESTORE_FILE` بده؛ یک state-dict ساده لزوماً Checkpoint قابل Resume نیست.

## 3) قرارداد ورودی Feature

این کیت از Featureهای فریم‌به‌فریم آماده استفاده می‌کند. ابتدا باید طبق `docs/feature_extraction.md` چهار آرایه را با Pipeline رسمی بسازی.

```text
data/
├── features/
│   ├── video_001/
│   │   ├── face.npy          # [T, 384]
│   │   ├── left_hand.npy     # [T, 384]
│   │   ├── right_hand.npy    # [T, 384]
│   │   ├── body_pose.npy     # [T, 14]
│   │   └── timestamps.npy   # [T], seconds from video start
│   └── ...
└── video_index.csv
```

`timestamps.npy` برای Pretraining الزامی نیست، اما برای اتصال Cueهای VTT به فریم‌ها در مرحله Translation به‌شدت توصیه می‌شود.

از فایل نمونه استفاده کن:

```bash
cp templates/video_index.csv data/video_index.csv
```

ستون‌های `video_index.csv`:

| ستون | توضیح |
|---|---|
| `video_id` | شناسه یکتای ویدیو |
| `signer_id` | شناسه Signer |
| `split` | یکی از `train`, `valid`, `test` |
| `face_path` | مسیر `face.npy` |
| `left_hand_path` | مسیر `left_hand.npy` |
| `right_hand_path` | مسیر `right_hand.npy` |
| `body_pose_path` | مسیر `body_pose.npy` |
| `timestamps_path` | مسیر `timestamps.npy` یا خالی |
| `vtt_path` | مسیر فایل VTT؛ برای مرحله Translation اختیاری است |

مسیرهای نسبی نسبت به `--data-root` تفسیر می‌شوند. مسیر مطلق هم پذیرفته می‌شود.

## 4) Split بدون نشت Signer

برای ارزیابی Signer-independent، یک Signer را برای Test و یک Signer دیگر را برای Validation کنار بگذار:

```bash
PYTHONPATH=src python -m shubert_data.split_by_signer \
  --input-csv data/video_index_all.csv \
  --output-csv data/video_index.csv \
  --test-signers signer_06 \
  --valid-signers signer_05
```

شناسه‌ها را با Signerهای واقعی جایگزین کن. برای پنج Signer، تقسیم ۳ Train، یک Validation و یک Test یک نقطه شروع است؛ ساعت هر Split را هم گزارش کن.

## 5) ساخت Window و Manifest رسمی SHuBERT

```bash
PYTHONPATH=src python -m shubert_data.prepare_windows \
  --index-csv data/video_index.csv \
  --data-root data \
  --output-dir data/shubert_pretrain \
  --split train \
  --window-size 1024 \
  --stride 896 \
  --min-tail 256
```

خروجی اصلی `data/shubert_pretrain/pretrain.tsv` دقیقاً قرارداد Dataset رسمی Fairseq در SHuBERT را رعایت می‌کند: پنج ستون Tab-separated، بدون Header: مسیر Face، Left Hand، Right Hand، Body Pose و طول Sequence.

Stride و Window Length پارامترهای دیتاست هستند، نه تغییر معماری. برای Pilot می‌توانی `--window-size 512 --stride 512` انتخاب کنی.

## 6) آموزش چهار K-means

K-means فقط با ویدیوهای `train` آموزش داده می‌شود. به‌صورت پیش‌فرض ۱۰٪ فریم‌های هر ویدیو نمونه‌برداری می‌شوند:

```bash
PYTHONPATH=src python -m shubert_data.train_kmeans \
  --index-csv data/video_index.csv --data-root data \
  --output-dir artifacts/shubert/kmeans --split train \
  --n-clusters 256 --sample-fraction 0.10 --seed 42
```

خروجی: `face_kmeans_256.pkl`, `lhand_kmeans_256.pkl`, `rhand_kmeans_256.pkl`, `body_kmeans_256.pkl`.

## 7) تولید Pseudo-label

```bash
PYTHONPATH=src python -m shubert_data.dump_kmeans_labels \
  --manifest data/shubert_pretrain/pretrain.tsv \
  --kmeans-dir artifacts/shubert/kmeans \
  --output-dir data/shubert_pretrain/labels --n-clusters 256
```

چهار فایل خروجی `face_256.km`, `lhand_256.km`, `rhand_256.km`, `body_256.km` هستند. ترتیب خط‌ها و تعداد Labelهای هر خط با Manifest هماهنگ است.

## 8) اعتبارسنجی Dataset

```bash
PYTHONPATH=src python -m shubert_data.validate_pretrain \
  --manifest data/shubert_pretrain/pretrain.tsv \
  --labels-dir data/shubert_pretrain/labels --n-clusters 256
```

تا وقتی این دستور موفق نشده، Training سنگین را شروع نکن.

## 9) اجرای Smoke Test و Training

```bash
export SHUBERT_MANIFEST="$PWD/data/shubert_pretrain/pretrain.tsv"
export SHUBERT_LABEL_DIR="$PWD/data/shubert_pretrain/labels"
export SHUBERT_RUN_DIR="$PWD/runs/shubert_smoke"
bash scripts/smoke_test.sh
```

بعد Pilot:

```bash
export SHUBERT_RUN_DIR="$PWD/runs/shubert_pilot"
bash scripts/train_pretraining.sh pretrain_local
```

برای Resume از یک Checkpoint کامل Fairseq:

```bash
export SHUBERT_RESTORE_FILE="/absolute/path/to/fairseq_checkpoint.pt"
bash scripts/train_pretraining.sh pretrain_local
```

اگر `SHUBERT_RESTORE_FILE` تنظیم نشده باشد، آموزش از وزن‌های تصادفی شروع می‌شود. برای Continued Pretraining باید Checkpoint با مدل و نسخه Fairseq این مخزن سازگار باشد.

تنظیمات paper-scale فقط در صورت داشتن ۸ GPU و حافظه کافی:

```bash
export WORLD_SIZE=8
bash scripts/train_pretraining.sh pretrain_paper
```

## 10) VTT و مرحله Translation

VTT وارد هدف Self-Supervised Pretraining نمی‌شود. برای مرحله بعدی، Cueها را با Timestampهای Feature هم‌تراز کن:

```bash
PYTHONPATH=src python -m shubert_data.vtt_to_jsonl \
  --index-csv data/video_index.csv --data-root data \
  --output-dir data/shubert_translation
```

خروجی `segments.train.jsonl`, `segments.valid.jsonl`, `segments.test.jsonl` شامل زمان Cue، Feature Index و متن خام/نرمال‌شده فارسی است. این Manifest ورودی مرحله Downstream Translation است؛ Decoder ترجمه در این Starter Kit آموزش داده نمی‌شود.

## نکات علمی و عملی

- مقاله اصلی تقریباً ۱۰۰۰ ساعت ASL برای Pretraining استفاده کرده است؛ ۵۰ ساعت داده ایرانی بازتولید کامل همان مقیاس نیست.
- برای ۵۰ ساعت، ابتدا Benchmark با Checkpoint رسمی را انجام بده؛ سپس اگر Checkpoint کامل قابل Resume داری Continued Pretraining را آزمایش کن.
- اگر Checkpoint قابل Resume نیست، Pretraining از صفر یک آزمایش مستقل است و نباید آن را معادل Adaptation گزارش کنی.
- K-means و هر آماره یادگیری‌شده فقط روی Train fit شود؛ Test Signer برای K-means یا انتخاب Hyperparameter استفاده نشود.
- این Starter Kit معماری SHuBERT را بازنویسی نمی‌کند؛ مدل و Task رسمی از upstream اجرا می‌شوند.

## منابع

- Paper: https://aclanthology.org/2025.acl-long.1397/
- Official code: https://github.com/ShesterG/SHuBERT
- Quickstart: https://github.com/ShesterG/SHuBERT/blob/main/QUICKSTART.md
- Dataset notes: https://github.com/ShesterG/SHuBERT/blob/main/DATASETS.md
