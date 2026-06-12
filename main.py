"""
🌿 Plant Disease Detection API
FastAPI - EfficientNetV2S - Arabic Output for Egyptian Farmers
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.efficientnet_v2 import preprocess_input
import json
import io
from PIL import Image
import os
import uvicorn

# ─────────────────────────────────────────────
#  إعدادات الـ API
# ─────────────────────────────────────────────
app = FastAPI(
    title="🌿 Plant Disease Detection API",
    description="API for detecting plant diseases using AI — tailored for Egyptian farmers",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
#  ترجمة أسماء النباتات للعربية
# ─────────────────────────────────────────────
PLANT_ARABIC = {
    "Apple": "تفاح",
    "Blueberry": "توت أزرق",
    "Cherry": "كرز",
    "Corn": "ذرة",
    "Grape": "عنب",
    "Orange": "برتقال",
    "Peach": "خوخ",
    "Pepper": "فلفل",
    "Potato": "بطاطس",
    "Raspberry": "توت العُلَيق",
    "Soybean": "فول الصويا",
    "Squash": "كوسة / قرع",
    "Strawberry": "فراولة",
    "Tomato": "طماطم",
}

DISEASE_ARABIC = {
    # ─── أمراض عامة ───────────────────────────────────────────────
    "healthy": "نبتة سليمة 🟢",
    "Powdery_mildew": "البياض الدقيقي",
    "Leaf_scorch": "احتراق الأوراق",
    "Target_Spot": "التبقع الدائري",
    "Mosaic_virus": "فيروس الفسيفساء",
    "Yellow_Leaf_Curl_Virus": "فيروس تجعد الأوراق الأصفر",
    "Late_blight": "اللفحة المتأخرة",
    "Early_blight": "اللفحة المبكرة",
    "Leaf_Mold": "عفن الأوراق",
    "Septoria_leaf_spot": "تبقع سبتوريا",
    "Spider_mites Two-spotted_spider_mite": "حلم العنكبوت ذو النقطتين",
    "Bacterial_spot": "التبقع البكتيري",
    "Black_rot": "العفن الأسود",
    "Esca_(Black_Measles)": "مرض الإسكا (الحصبة السوداء)",
    "Leaf_blight_(Isariopsis_Leaf_Spot)": "لفحة الأوراق",
    "Haunglongbing_(Citrus_greening)": "مرض خضرة الحمضيات",
    "Cedar_apple_rust": "صدأ التفاح (السيدار)",
    "Black_Measles": "الحصبة السوداء",
    "Common_rust_": "الصدأ الشائع",
    "Gray_leaf_spot": "التبقع الرمادي",
    "Northern_Leaf_Blight": "لفحة الأوراق الشمالية",
    "Cercospora_leaf_spot Gray_leaf_spot": "تبقع سيركوسبورا الرمادي",
    "Esca": "مرض الإسكا",
    "Leaf_blight": "لفحة الأوراق",
    "Apple_scab": "جرب التفاح",
}

SEVERITY_LEVELS = {
    "سليم": {"severity_level": "لا يوجد", "color": "أخضر 🟢"},
    "منخفض": {"severity_level": "منخفض", "color": "أصفر 🟡"},
    "متوسط": {"severity_level": "متوسط", "color": "برتقالي 🟠"},
    "عالي": {"severity_level": "عالي", "color": "أحمر 🔴"},
}

# ─────────────────────────────────────────────
#  تعليمات العلاج بالعربية (مفاتيح بالإنجليزية)
# ─────────────────────────────────────────────
TREATMENT_GUIDE = {
    "البياض الدقيقي": {
        "treatment": "رش كبريت رطب أو بيكربونات الصوديوم (1 ملعقة / لتر ماء)",
        "prevention": "تهوية النباتات وتجنب الرطوبة الزائدة",
        "pesticides": "Sulfur / Myclobutanil",
        "severity": "متوسط",
    },
    "اللفحة المتأخرة": {
        "treatment": "رش مانكوزيب أو كلوروثالونيل فوراً — ازالة الأجزاء المصابة",
        "prevention": "تجنب الري من فوق وضمان تصريف جيد للماء",
        "pesticides": "Mancozeb / Chlorothalonil / Metalaxyl",
        "severity": "عالي",
    },
    "اللفحة المبكرة": {
        "treatment": "رش نحاس أو مانكوزيب — إزالة الأوراق السفلية المصابة",
        "prevention": "تدوير المحاصيل ومقاومة الحشرات الناقلة",
        "pesticides": "Copper / Mancozeb",
        "severity": "متوسط",
    },
    "التبقع البكتيري": {
        "treatment": "رش مبيدات نحاسية — إتلاف الأجزاء المصابة شديداً",
        "prevention": "استخدام بذور معتمدة ونظيفة",
        "pesticides": "Copper hydroxide / Streptomycin",
        "severity": "متوسط",
    },
    "العفن الأسود": {
        "treatment": "إزالة الأجزاء المصابة ورش مبيدات فطرية",
        "prevention": "التقليم الجيد وإزالة المخلفات النباتية",
        "pesticides": "Captan / Thiophanate-methyl",
        "severity": "عالي",
    },
    "تبقع سبتوريا": {
        "treatment": "رش كلوروثالونيل أو مانكوزيب",
        "prevention": "عدم ترطيب الأوراق وتقليم النباتات",
        "pesticides": "Chlorothalonil / Mancozeb",
        "severity": "متوسط",
    },
    "حلم العنكبوت ذو النقطتين": {
        "treatment": "رش زيت النيم أو مبيدات حشرية مخصصة للأكاروسات",
        "prevention": "رفع رطوبة الهواء وتجنب الإجهاد المائي",
        "pesticides": "Abamectin / Bifenazate / Neem oil",
        "severity": "متوسط",
    },
    "فيروس الفسيفساء": {
        "treatment": "لا علاج كيميائي — إزالة وإتلاف النباتات المصابة",
        "prevention": "مقاومة الحشرات الناقلة (المن) ورش مبيدات حشرية",
        "pesticides": "لا يوجد — مكافحة ناقل المرض",
        "severity": "عالي",
    },
    "فيروس تجعد الأوراق الأصفر": {
        "treatment": "لا علاج — إزالة وإتلاف النباتات المصابة فوراً",
        "prevention": "مكافحة الذبابة البيضاء الناقلة للفيروس",
        "pesticides": "مبيدات ضد الذبابة البيضاء",
        "severity": "عالي",
    },
    "عفن الأوراق": {
        "treatment": "تحسين التهوية وتقليل الرطوبة — رش كلوروثالونيل",
        "prevention": "تجنب الزراعة الكثيفة",
        "pesticides": "Chlorothalonil / Copper",
        "severity": "منخفض",
    },
    "الصدأ الشائع": {
        "treatment": "رش مبيدات ثلاثية الأزول أو مانكوزيب",
        "prevention": "استخدام أصناف مقاومة",
        "pesticides": "Triazole fungicides / Mancozeb",
        "severity": "متوسط",
    },
    "التبقع الرمادي": {
        "treatment": "رش مبيدات فطرية عند ظهور الأعراض",
        "prevention": "تدوير المحاصيل وزراعة أصناف مقاومة",
        "pesticides": "Strobilurin / Triazole",
        "severity": "متوسط",
    },
    "لفحة الأوراق الشمالية": {
        "treatment": "رش مبيدات فطرية مبكراً قبل انتشار المرض",
        "prevention": "استخدام أصناف هجينة مقاومة",
        "pesticides": "Azoxystrobin / Propiconazole",
        "severity": "متوسط",
    },
    "جرب التفاح": {
        "treatment": "رش مبيدات فطرية — إزالة الأوراق المتساقطة المصابة",
        "prevention": "الالتقليم الجيد وتحسين التهوية",
        "pesticides": "Captan / Myclobutanil / Copper",
        "severity": "متوسط",
    },
    "صدأ التفاح (السيدار)": {
        "treatment": "رش مبيدات الثلاثي أزول عند بداية النمو",
        "prevention": "إزالة الأشجار الوسيطة من السيدار بالقرب من البستان",
        "pesticides": "Myclobutanil / Propiconazole",
        "severity": "متوسط",
    },
    "مرض خضرة الحمضيات": {
        "treatment": "لا علاج كيميائي — إتلاف الأشجار المصابة",
        "prevention": "مكافحة حشرة البسيلا الناقلة",
        "pesticides": "مبيدات حشرية ضد البسيلا",
        "severity": "عالي",
    },
    "التبقع الدائري": {
        "treatment": "رش مانكوزيب أو كوبر",
        "prevention": "تجنب الإجهاد المائي والسماد الزائد",
        "pesticides": "Mancozeb / Copper",
        "severity": "منخفض",
    },
    "احتراق الأوراق": {
        "treatment": "تحسين الري وتجنب الإجهاد الحراري — قد يكون سبب فطري",
        "prevention": "ري منتظم وملائم",
        "pesticides": "حسب السبب — استشر خبير زراعي",
        "severity": "منخفض",
    },
    "نبتة سليمة 🟢": {
        "treatment": "لا يلزم علاج",
        "prevention": "استمر في الرعاية الجيدة والري المنتظم والتسميد المناسب",
        "pesticides": "لا يوجد",
        "severity": "سليم",
    },
}

# ─────────────────────────────────────────────
#  تحميل الموديل والكلاسات عند بدء الـ API
# ─────────────────────────────────────────────
MODEL = None
CLASS_NAMES = []
IMG_SIZE = (224, 224)


@app.on_event("startup")
async def load_model():
    global MODEL, CLASS_NAMES

    model_path = os.getenv("MODEL_PATH", "plant_disease_model_final.keras")
    classes_path = os.getenv("CLASSES_PATH", "class_names.json")

    # ── تحميل الكلاسات ──────────────────────
    if not os.path.exists(classes_path):
        raise FileNotFoundError(f"❌ Class names file not found: {classes_path}")
    with open(classes_path, "r", encoding="utf-8") as f:
        CLASS_NAMES = json.load(f)
    print(f"✅ Loaded {len(CLASS_NAMES)} classes")

    # ── تحميل الموديل ───────────────────────
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"❌ Model file not found: {model_path}")
    MODEL = tf.keras.models.load_model(model_path)
    print(f"✅ Loaded model: {model_path}")


# ─────────────────────────────────────────────
#  دوال مساعدة
# ─────────────────────────────────────────────

def translate_class(class_name: str) -> dict:
    """تحويل اسم الكلاس الإنجليزي لعربي مع إبقاء الكيز إنجليزي"""
    parts = class_name.split("___")
    plant_en = parts[0] if len(parts) > 0 else class_name
    disease_en = parts[1] if len(parts) > 1 else "healthy"

    plant_ar = PLANT_ARABIC.get(plant_en, plant_en.replace("_", " "))

    # ترجمة المرض
    disease_ar = None
    for key, val in DISEASE_ARABIC.items():
        if key.lower() in disease_en.lower() or disease_en.lower() in key.lower():
            disease_ar = val
            break
    if disease_ar is None:
        disease_ar = disease_en.replace("_", " ")

    return {
        "plant": plant_ar,
        "disease": disease_ar,
    }


def get_treatment(disease_ar: str) -> dict:
    """جلب تعليمات العلاج بالعربية"""
    # بحث مباشر
    if disease_ar in TREATMENT_GUIDE:
        return TREATMENT_GUIDE[disease_ar]
    # بحث جزئي
    for key, val in TREATMENT_GUIDE.items():
        if key in disease_ar or disease_ar in key:
            return val
    return {
        "treatment": "استشر مهندس زراعي متخصص",
        "prevention": "المتابعة الدورية للمحصول",
        "pesticides": "حسب توصية المهندس الزراعي",
        "severity": "غير محدد"
    }


def prepare_image(image_bytes: bytes) -> np.ndarray:
    """تحضير الصورة للموديل"""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize(IMG_SIZE, Image.LANCZOS)
    arr = np.array(img, dtype=np.float32)
    arr = preprocess_input(arr)
    return np.expand_dims(arr, axis=0)


# ─────────────────────────────────────────────
#  Endpoints
# ─────────────────────────────────────────────

@app.get("/", summary="Home Page")
async def root():
    return {
        "message": "🌿 أهلاً بك في API كشف أمراض النباتات للمزارع المصري",
        "version": "1.0.0",
        "model": "EfficientNetV2S",
        "supported_diseases_count": len(CLASS_NAMES),
        "usage": "أرسل صورة النبتة على /predict وهتاخد التشخيص فوراً",
        "documentation": "/docs",
    }


@app.get("/health", summary="Check API Health")
async def health():
    return {
        "status": "يعمل ✅" if MODEL is not None else "الموديل لم يتحمل ❌",
        "model_loaded": MODEL is not None,
        "classes_count": len(CLASS_NAMES),
    }


@app.post("/debug", summary="🔧 Debug preprocessing issues")
async def debug_preprocessing(file: UploadFile = File(...)):
    if MODEL is None:
        raise HTTPException(status_code=503, detail="الموديل لم يتحمل")

    image_bytes = await file.read()
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize(IMG_SIZE, Image.LANCZOS)
    arr_raw = np.array(img, dtype=np.float32)

    def top3(preds):
        idx = np.argsort(preds)[-3:][::-1]
        return [{"class_name": CLASS_NAMES[i], "confidence": f"{preds[i] * 100:.2f}%"} for i in idx]

    def calc_entropy(preds):
        return float(-(preds * np.log(preds + 1e-9)).sum())

    arr1 = preprocess_input(arr_raw.copy())
    pred1 = MODEL.predict(np.expand_dims(arr1, 0), verbose=0)[0]

    arr2 = arr_raw.copy() / 255.0
    pred2 = MODEL.predict(np.expand_dims(arr2, 0), verbose=0)[0]

    arr3 = preprocess_input(arr_raw.copy() / 255.0)
    pred3 = MODEL.predict(np.expand_dims(arr3, 0), verbose=0)[0]

    return {
        "guidance": "الطريقة اللي فيها entropy أعلى وقيم top-3 متنوعة هي الصح",
        "method_1_preprocess_input_only": {
            "description": "✅ الموصى بها — preprocess_input على 0-255",
            "top_3": top3(pred1),
            "entropy": round(calc_entropy(pred1), 4),
        },
        "method_2_div255_only": {
            "description": "⚠️ تقسيم على 255 بدون preprocess_input",
            "top_3": top3(pred2),
            "entropy": round(calc_entropy(pred2), 4),
        },
        "method_3_div255_then_preprocess": {
            "description": "❌ خطأ مزدوج — div255 ثم preprocess_input",
            "top_3": top3(pred3),
            "entropy": round(calc_entropy(pred3), 4),
        },
        "note": "entropy > 1.0 يعني الموديل شغال صح — entropy ≈ 0 يعني مشكلة في preprocessing",
    }


@app.post("/predict", summary="Diagnose Plant Disease 🌿")
async def predict(file: UploadFile = File(..., description="صورة النبتة (JPG / PNG)")):
    if MODEL is None:
        raise HTTPException(status_code=503, detail="الموديل لم يتحمل بعد، حاول تاني")

    allowed_types = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"نوع الملف غير مدعوم: {file.content_type} — المسموح: JPG / PNG"
        )

    try:
        image_bytes = await file.read()
        img_array = prepare_image(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"خطأ في قراءة الصورة: {str(e)}")

    try:
        predictions = MODEL.predict(img_array, verbose=0)[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"خطأ في الموديل: {str(e)}")

    top_idx = int(np.argmax(predictions))
    top_class = CLASS_NAMES[top_idx]
    top_conf = float(predictions[top_idx]) * 100

    top5_idx = np.argsort(predictions)[-5:][::-1]
    top5 = []
    for i, idx in enumerate(top5_idx):
        trans = translate_class(CLASS_NAMES[idx])
        top5.append({
            "rank": i + 1,
            "original_class": CLASS_NAMES[idx],
            "plant": trans["plant"],
            "disease": trans["disease"],
            "confidence": f"{float(predictions[idx]) * 100:.2f}%",
        })

    translated = translate_class(top_class)
    disease_ar = translated["disease"]
    plant_ar = translated["plant"]

    is_healthy = "healthy" in top_class.lower()
    plant_status = "سليمة ✅" if is_healthy else "مريضة ❌"

    treatment = get_treatment(disease_ar)
    severity = treatment.get("severity", "غير مححدد")

    if top_conf >= 90:
        confidence_level = "عالية جداً ✅"
    elif top_conf >= 70:
        confidence_level = "عالية"
    elif top_conf >= 50:
        confidence_level = "متوسطة"
    else:
        confidence_level = "منخفضة — صوّر النبتة بوضوح أكثر"

    result = {
        "diagnosis": {
            "plant": plant_ar,
            "disease": disease_ar,
            "plant_status": plant_status,
            "confidence_percentage": f"{top_conf:.1f}%",
            "confidence_level": confidence_level,
            "disease_severity": severity,
        },
        "treatment_and_prevention": {
            "treatment_method": treatment["treatment"],
            "prevention": treatment["prevention"],
            "recommended_pesticides": treatment["pesticides"],
        },
        "farmer_tip": _farmer_tip(is_healthy, top_conf, severity),
        "top_5_results": top5,
        "additional_info": {
            "original_class_name": top_class,
            "supported_diseases_count": len(CLASS_NAMES),
            "model_architecture": "EfficientNetV2S",
            "disclaimer": "هذا التشخيص استرشادي — استشر مهندس زراعي للتأكد",
        },
    }

    return JSONResponse(content=result, media_type="application/json; charset=utf-8")


def _farmer_tip(is_healthy: bool, confidence: float, severity: str) -> str:
    if is_healthy:
        return "✅ نبتتك سليمة! استمر في الرعاية الجيدة والمتابعة المنتظمة."
    elif severity == "عالي":
        return "⚠️ المرض خطير! تصرف سريعاً وابدأ العلاج فوراً لتجنب انتشاره على المحصول كله."
    elif confidence < 60:
        return "📸 الثقة في التشخيص منخفضة — جرب تصوير الأوراق المصابة بوضوح أكثر في ضوء جيد."
    elif severity == "متوسط":
        return "🌿 المرض في مرحلة يمكن السيطرة عليها — طبق العلاج المذكور في أقرب وقت."
    else:
        return "🌱 المرض خفيف — تابع النبتة وطبق الوقاية الموضحة."


@app.get("/classes", summary="Get Supported Diseases List")
async def get_classes():
    classes_ar = []
    for cls in CLASS_NAMES:
        translated = translate_class(cls)
        classes_ar.append({
            "original_name": cls,
            "plant": translated["plant"],
            "disease": translated["disease"],
        })
    return {
        "supported_diseases_count": len(CLASS_NAMES),
        "classes_list": classes_ar,
    }


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)