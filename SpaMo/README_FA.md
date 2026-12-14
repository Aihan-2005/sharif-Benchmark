# بسته کامل راه‌اندازی SpaMo برای دیتاست فارسی

این ZIP شامل **کدهای اتصال فارسی، تنظیمات، پیش‌پردازش، استخراج ویژگی، اعتبارسنجی و نصب‌کننده** است.
نصب‌کننده، کد اصلی SpaMo را از مخزن رسمی و روی commit ثابت زیر دریافت می‌کند و تغییرات فارسی را
روی همان ساختار اصلی اعمال می‌کند:

- مخزن رسمی: https://github.com/eddie-euijun-hwang/SpaMo
- commit ثابت: `aee7f8b6ea8201b710690adcce6f46260dd11bba`

**چرا سورس اصلی داخل ZIP کپی نشده؟** مخزن SpaMo در شاخه اصلی فایل مجوز بازتوزیع (LICENSE) ندارد.
برای اینکه کد دارای حق نشر را بدون مجوز دوباره توزیع نکنم، اسکریپت نصب، سورس را مستقیماً از
مخزن رسمی می‌گیرد. پس از اجرای نصب‌کننده، پوشه پروژه شامل کل ساختار اصلی به‌علاوه همه تغییرات
فارسی خواهد بود.

## 1. ساخت پروژه کامل

Linux / macOS:
```bash
unzip SpaMo_Persian_Complete.zip
cd SpaMo_Persian_Complete
bash install.sh
```

به‌صورت پیش‌فرض پروژه در `../SpaMo-Persian` ساخته می‌شود. برای تعیین مسیر:
```bash
bash install.sh /path/to/SpaMo-Persian
```

پیش‌نیاز نصب: `git`، Python 3.9 یا 3.10 و دسترسی اینترنت برای دریافت سورس و مدل‌های Hugging Face.

## 2. نصب محیط اصلی

```bash
cd ../SpaMo-Persian
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-persian.txt
```

برای CUDA، نسخه PyTorch سازگار با CUDA سیستم خودت را نصب کن. فایل requirements اصلی نسخه PyTorch پروژه
را مشخص می‌کند؛ اگر CUDA خاصی داری، قبل از نصب آن را با نسخه سازگار جایگزین کن.

## 3. فرمت دیتاست

فایل `data/manifest.csv` را از روی `data/manifest_template.csv` بساز:

```csv
id,video_path,text,split
clip_0001,videos/clip_0001.mp4,سلام حال شما چطور است؟,train
clip_0002,videos/clip_0002.mp4,امروز هوا خوب است.,dev
clip_0003,videos/clip_0003.mp4,از دیدن شما خوشحالم.,test
```

هر ردیف یک کلیپ کامل و ترجمه فارسی آن است. ستون‌های اجباری:
`id`, `video_path`, `text`, `split`.

مقادیر split باید `train`, `dev`, `test` باشند؛ `val` و `validation` نیز به `dev` تبدیل می‌شوند.
مسیر ویدئو می‌تواند مطلق یا نسبت به `--video_root` باشد.

بررسی manifest:
```bash
python scripts/check_persian_manifest.py --manifest data/manifest.csv --video_root .
```

## 4. استخراج ویژگی‌های SpaMo

SpaMo به دو جریان ویژگی نیاز دارد:
- ویژگی فضایی CLIP ViT-L/14 با S2 scales `[1, 2]` و خروجی 2048 بعدی.
- ویژگی حرکتی VideoMAE-Large با خروجی 1024 بعدی.

```bash
python scripts/extract_persian_features.py \
  --manifest data/manifest.csv \
  --video_root . \
  --feature_root data/features \
  --device cuda:0
```

اولین اجرا وزن‌های عمومی CLIP و VideoMAE را از Hugging Face می‌گیرد. استخراج ویژگی ممکن است زمان‌بر و
نیازمند GPU و فضای ذخیره‌سازی باشد.

ساختار خروجی:
```text
data/features/
  spatial/train/clip_0001.npy
  spatial/dev/clip_0002.npy
  spatial/test/clip_0003.npy
  temporal/train/clip_0001.npy
  temporal/dev/clip_0002.npy
  temporal/test/clip_0003.npy
```

بعد از استخراج:
```bash
python scripts/check_persian_features.py \
  --manifest data/manifest.csv \
  --feature_root data/features
```

## 5. آموزش و ارزیابی

```bash
python main.py -c configs/finetune_persian.yaml -e bleu
```

ارزیابی با checkpoint:
```bash
python main.py -c configs/finetune_persian.yaml \
  --train False --test True --ckpt /path/to/checkpoint
```

مدل زبانی اولیه `google/mt5-base` است؛ این مدل چندزبانه است و برای شروع آزمایش فارسی انتخاب شده،
نه تضمین کیفیت نهایی. در صورت کمبود حافظه، `batch_size` و `max_frame_len` را کم کن.

## تغییرات اصلی این نسخه

1. Dataset فارسی با خواندن manifest به‌جای annotation اختصاصی Phoenix.
2. خواندن ویژگی‌های `.npy` با کنترل ابعاد و خطایابی مسیرها.
3. نرمال‌سازی حروف عربی/فارسی (ي/ی و ك/ک) بدون حذف متن فارسی.
4. خروجی DataLoader با همان کلیدهایی که `FlanT5SLT.get_inputs` اصلی انتظار دارد.
5. استفاده از `AutoModelForSeq2SeqLM` تا checkpoint مدل mT5 درست بارگذاری شود.
6. معیار BLEU با tokenizer=`none` برای حفظ مرزبندی واژه‌های فارسی.
7. غیرفعال‌کردن in-context examples انگلیسی/فرانسوی/اسپانیایی در تنظیمات فارسی.
8. اصلاح parsing گزینه‌های boolean در CLI.

## محدودیت‌های مهم

- این بسته وزن مدل، ویدئوهای دیتاست یا checkpoint آموزش‌دیده ندارد.
- اجرای کامل آموزش روی GPU و دیتاست واقعی اینجا انجام نشده است؛ کدهای Python از نظر syntax بررسی می‌شوند.
- این معماری در این پیاده‌سازی، ترجمه کلیپ به جمله است و زمان‌بندی کلمه‌به‌کلمه تولید نمی‌کند.
- تقسیم train/dev/test را ترجیحاً بر اساس signer یا جلسه ضبط انجام بده تا نشت داده رخ ندهد.
