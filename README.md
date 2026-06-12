# 🌿 API كشف أمراض النباتات للمزارع المصري

## المتطلبات
- Python 3.9+
- ملف الموديل: `plant_disease_model_final.keras`
- ملف الكلاسات: `class_names.json`

## التثبيت والتشغيل

```bash
# 1. تثبيت المكتبات
pip install -r requirements.txt

# 2. ضع ملفات الموديل في نفس المجلد
#    plant_disease_model_final.keras
#    class_names.json

# 3. تشغيل الـ API
python main.py
# أو
uvicorn main:app --host 0.0.0.0 --port 8000
```

الـ API هيشتغل على: `http://localhost:8000`
التوثيق التلقائي: `http://localhost:8000/docs`

---

## مثال على الاستخدام

### باستخدام curl
```bash
curl -X POST "http://localhost:8000/predict" \
     -H "accept: application/json" \
     -F "file=@صورة_نبتة.jpg"
```

### باستخدام Python
```python
import requests

url = "http://localhost:8000/predict"
with open("صورة_نبتة.jpg", "rb") as f:
    response = requests.post(url, files={"file": f})

result = response.json()
print(result)
```

---

## مثال على الـ JSON الناتج

```json
{
  "التشخيص": {
    "النبات": "طماطم",
    "المرض": "اللفحة المتأخرة",
    "حالة_النبتة": "مريضة ❌",
    "نسبة_الثقة": "97.3%",
    "مستوى_الثقة": "عالية جداً ✅",
    "مستوى_خطورة_المرض": "عالي"
  },
  "العلاج_والوقاية": {
    "طريقة_العلاج": "رش مانكوزيب أو كلوروثالونيل فوراً — ازالة الأجزاء المصابة",
    "الوقاية": "تجنب الري من فوق وضمان تصريف جيد للماء",
    "المبيدات_الموصى_بها": "Mancozeb / Chlorothalonil / Metalaxyl"
  },
  "نصيحة_للمزارع": "⚠️ المرض خطير! تصرف سريعاً وابدأ العلاج فوراً لتجنب انتشاره على المحصول كله.",
  "أفضل_5_نتائج": ["..."],
  "معلومات_إضافية": {
    "اسم_الكلاس_الأصلي": "Tomato___Late_blight",
    "عدد_الأمراض_المدعومة": 38,
    "الموديل": "EfficientNetV2S",
    "ملاحظة": "هذا التشخيص استرشادي — استشر مهندس زراعي للتأكد"
  }
}
```

---

## الـ Endpoints

| Endpoint | Method | الوصف |
|----------|--------|-------|
| `/` | GET | الصفحة الرئيسية |
| `/health` | GET | فحص حالة الـ API |
| `/predict` | POST | تشخيص صورة نبتة |
| `/classes` | GET | قائمة الأمراض المدعومة |
| `/docs` | GET | توثيق تلقائي (Swagger) |

---

## المتغيرات البيئية (اختياري)
```bash
export MODEL_PATH="plant_disease_model_final.keras"
export CLASSES_PATH="class_names.json"
```
