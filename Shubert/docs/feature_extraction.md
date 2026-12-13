# Feature extraction contract

این پروژه عمداً استخراج تصویر خام را از کد Pretraining جدا کرده است. SHuBERT روی چهار آرایه فریم‌به‌فریم آموزش می‌بیند و این کیت مسئول ساخت Manifest، Window و Pseudo-label است.

برای تولید Featureها، مسیر رسمی را دنبال کن:
- https://github.com/ShesterG/SHuBERT/blob/main/QUICKSTART.md
- https://github.com/ShesterG/SHuBERT/blob/main/DATASETS.md

مراحل upstream:
1. Crop کردن Signer از ویدیوی خام (YOLOv8).
2. استخراج Landmarkها با MediaPipe.
3. Crop نواحی Face و دو Hand.
4. استخراج Body Pose با ۷ Landmark بالاتنه و تبدیل به ۱۴ مقدار.
5. استخراج DINOv2 Face و Hand Embedding با Checkpointهای Fine-tuned رسمی.

قرارداد خروجی برای هر ویدیو:
- `face.npy`: `[T,384]`
- `left_hand.npy`: `[T,384]`
- `right_hand.npy`: `[T,384]`
- `body_pose.npy`: `[T,14]`
- `timestamps.npy`: `[T]` و بر حسب ثانیه از ابتدای ویدیو

## الزام Alignment

چهار Stream باید دقیقاً از همان Frame Indexها ساخته شوند. صرفاً برابر بودن تعداد فریم‌ها کافی نیست؛ ترتیب زمانی نیز باید یکسان باشد. Timestampها باید strictly increasing باشند.

اگر ویدیوها FPS متفاوت دارند، همه Extractorها باید از یک Sampling Schedule مرکزی استفاده کنند. زمان‌ها را از روی FPS فرضی بازسازی نکن؛ Timestamp واقعی را ذخیره کن.

## نکته درباره Pipeline رسمی

مخزن رسمی شامل اسکریپت‌های مخصوص محیط محاسباتی نویسندگان است و بعضی Shell Scriptها مسیرهای SLURM و مسیرهای Checkpoint را به‌صورت Placeholder دارند. قبل از اجرای آن‌ها باید مسیرها را با ساختار خودت تنظیم کنی. این Starter Kit به عمد مدل یا Extractorهای رسمی را بی‌صدا تغییر نمی‌دهد.
