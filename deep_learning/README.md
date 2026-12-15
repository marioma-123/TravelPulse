# Deep Learning لمشروع TravelPulse

محاولة جادّة إننا نتوقع سعر الليلة بشبكة عصبية، بنفس الداتا ونفس الـfeatures ونفس الـsplit
اللي موديل الـtrees اشتغل عليهم، عشان نقدر نقارن الأرقام على بعض.

**النتيجة باختصار: الشبكة العصبية طلعت أضعف من الـtrees، فالـtrees فضلت هي الموديل
المستخدم في الـdeployment.** الأرقام اللي تحت كلها مقاسة فعليًا على الـtest split، مفيش
رقم واحد منها مكتوب بالتقدير.

---

## 1. الداتا والـsplit

| حاجة | القيمة |
|---|---|
| الداتا | `data/processed/listings_final.csv` |
| التقسيم | `data/processed/split_assignment.csv` (نفس التقسيم المجمّد بتاع الفريق) |
| الصفوف بعد فلترة السعر الناقص والـoutliers | 27,892 من 41,183 |
| Train | 22,605 صف |
| Test | 5,287 صف |
| Hosts موجودين في الاتنين | 0 |

التقسيم مأخوذ بالحرف من `split_assignment.csv`، مفيش `GroupShuffleSplit` جديد ولا أي
random split، فالـtest rows هي هي اللي الـtrees اتقيّمت عليها.

## 2. الـfeatures

نفس الـ59 عمود بالحرف من `machine_learning/Airbnb_Price_Prediction.ipynb`:

- 32 feature رقمي (موقع، مواصفات الوحدة، بيانات المضيف، النشاط والتقييمات)
- target encoding للحي (`nbh_te`) بنفس طريقة الـnotebook (out-of-fold على الـtrain)
- one-hot لـ `city`, `room_type`, `property_type`

مفيش أي feature جديد اتضاف، عشان المقارنة تفضل عادلة. الـimputation كمان بنفس المنطق
(median جوّه مجموعة `room_type` + `accommodates`، وبعدها median الـtrain).

**الهدف:** `log1p(price)`، والمقاييس بتتحسب بعد `expm1` على السعر الحقيقي — نفس اللي
الـnotebook بتاع الـtrees بيعمله بالظبط.

## 3. اللي اتجرّب

الشبكة `MLPRegressor` من scikit-learn (CPU بس، مفيش GPU هنا):

- `StandardScaler` على الـfeatures، fit على الـtrain بس
- ReLU، Adam، L2 (`alpha`)، batch size، learning rate
- early stopping **يدوي**: الـvalidation slice بتتاخد من الـtrain بس ومقسومة بالـhost
  (عشان مفيش host يبقى في التدريب والتحقق في نفس الوقت). الـ`early_stopping=True` الجاهزة
  في sklearn بتقسّم عشوائي، فمش استخدمناها.
- **31 تجربة** (`results/grid_search.json`): 4 معماريات × 3 قيم `alpha` × 2 learning rate،
  وبعدها 7 تجارب أكبر (512-256، 384-192) و `tanh`، كلها على نفس الـvalidation
- أفضل إعداد: طبقتين 512 و 256، `alpha=3e-3`، `lr=5e-4`، batch=512، 35 epoch
- **3 seeds** مختلفة ومتوسط توقعاتهم، لأن الشبكة بتتغير كتير مع التهيئة

الـtest set متلمسش في أي خطوة من دول: اختيار المعمارية وعدد الـepochs كله من الـvalidation
اللي جوّه الـtrain.

## 4. الأرقام الحقيقية على الـtest

| الموديل | MAE | RMSE | R² |
|---|---|---|---|
| XGBoost (نفس الـsplit ونفس الـfeatures) | **40.69** | **60.68** | **0.769** |
| MLP، متوسط 3 seeds | 43.48 | 70.95 | 0.684 |
| MLP، seed 42 لوحده | 46.26 | 74.39 | 0.652 |
| MLP، seed 7 لوحده | 45.11 | 75.80 | 0.639 |
| MLP، seed 2024 لوحده | 44.51 | 70.18 | 0.691 |

للعلم: الورقة بتاعت الفريق مكتوب فيها XGBoost عند MAE 41.36 / RMSE 60.91 / R² 0.763.
لما أعدنا تدريب XGBoost هنا على `split_assignment.csv` طلع 40.69 / 60.68 / 0.769، يعني
نفس المستوى، وده اللي بيخلّي المقارنة مع الشبكة منطقية.

**الشبكة أضعف في كل مدينة، مش في المتوسط بس:**

| المدينة | MAE للشبكة | MAE للـXGBoost |
|---|---|---|
| Amsterdam | 62.20 | 59.91 |
| Barcelona | 40.43 | 36.58 |
| Berlin | 34.93 | 33.68 |
| Columbus | 41.53 | 37.23 |

أحسن seed لوحده (44.51) لسه أعلى MAE من الـXGBoost بـ3.8 دولار، والفرق في RMSE أكبر
(حوالي 10 دولار)، يعني الشبكة بتغلط غلطات كبيرة أكتر، مش بس غلطات صغيرة كتير.

## 5. الصور

**منحنى التدريب** — الـloss (MSE على log السعر) للـtrain والـvalidation، وعلى اليمين الـvalidation
MAE بالسعر الحقيقي. الشبكة بتتحسن بسرعة في أول 15-20 epoch وبعدها بتثبت، وأفضل epoch كان 35
على الـvalidation slice (اللي جوّه الـtrain بس).

![training and validation curves](figures/training_curves.png)

**مقارنة MAE و RMSE** — الشبكة والـXGBoost متقاسين هنا على نفس الـtest rows، والـblend رقمه
من ورقة الفريق (41.36 / 60.91) **ومش متقاس هنا**، عشان كده لونه رمادي ومكتوب عليه
"not re-measured".

![MAE and RMSE comparison](figures/model_comparison.png)

## 6. ليه الـtrees فضلت في الـdeployment

1. **الداتا جدولية وصغيرة.** 22 ألف صف و59 عمود. الـtrees هي الأنسب للحالة دي، والشبكات
   بتحتاج داتا أكبر أو نص أو بنية مختلفة عشان تتفوق.
2. **الشبكة بتعمل extrapolation بره المدى.** أعلى سعر في التدريب 714 دولار، والشبكة طلعت
   توقعات 2733 و 3129 و 2063 دولار (0.19% و0.08% و0.02% من صفوف الاختبار فوق أعلى سعر
   في التدريب). الـtrees مستحيل تطلع قيمة بره مدى اللي شافته، وده أأمن في التعامل مع سعر
   لليلة.
3. **الفرق مش noise.** الفرق ثابت في المتوسط وفي كل مدينة، ومش بيختفي مع seed أحسن.
4. **التكلفة.** موديل الـtrees متصدّر وشغال في الـAPI، والشبكة مش هتضيف دقة، فمفيش سبب
   نغيّر حاجة شغالة.

الخلاصة العملية: الشبكة اتحطت كتجربة موثّقة، والـAPI زي ما هو على XGBoost.

## 7. إيه اللي هيتغير لو الداتا زادت

- **نص حر وتاريخ أسعار:** الشبكة بتستفيد أكتر بكتير من داتا نصية (وصف الوحدة، عنوان
  الإعلان، صور). الـtrees مش بتستفيد منها كده.
- **سلاسل زمنية:** لو دخل تاريخ الأسعار اليومية (الـcalendar) بقى عندنا بعد زمني حقيقي،
  وساعتها LSTM/GRU أو transformer صغير يبقى منطقي أكتر من MLP.
- **عدد الصفوف:** لو الداتا وصلت مئات الآلاف من الصفوف أو ضمّينا مدن أكتر، الفرق بيقل
  والشبكة ممكن تعدّي الـtrees، بس ساعتها محتاجة GPU وتجارب أطول.
- **تعديل ممكن يقرّب الفرق:** لو قصّينا توقعات الشبكة عند أقصى سعر في التدريب، الـRMSE
  المفروض يتحسن، بس ده مش قاسيناه ومش حل للمشكلة الأصلية: الـtrees أحسن من الشبكة حتى
  قبل أي قص.

## 8. الملفات

```text
deep_learning/
├── Deep_Learning_Price_Model.ipynb   الـnotebook (متشغّل، فيه الـoutputs والرسومات)
├── train_mlp.py                      سكربت الـ31 تجربة (بيحفظ results/grid_search.json)
├── figures/training_curves.png       منحنى الـloss والـvalidation MAE
├── figures/model_comparison.png      مقارنة MAE و RMSE مع الـXGBoost والـblend
├── results/grid_search.json          نتيجة كل تجربة: validation MAE وعدد الـepochs
├── requirements.txt                  المكتبات وإصداراتها
└── README.md                         الملف ده
```

### إزاي تشغّله

```bash
pip install -r deep_learning/requirements.txt
jupyter notebook deep_learning/Deep_Learning_Price_Model.ipynb   # يعمل كل حاجة من الأول
python deep_learning/train_mlp.py                                 # الـgrid الكامل (حوالي 6 دقايق على CPU)
```

الـnotebook بيدوّر على `data/processed/` من مكان الريبو، فبيشتغل من جوّه `deep_learning/`
أو من root الريبو.

## 9. ملاحظات وحدود

- كل الأرقام من تشغيل على CPU هنا. الـnotebook بياخد حوالي دقيقة ونصف (التدريب النهائي
  لوحده حوالي 65 ثانية).
- مفيش أي tuning على الـtest، ولا أي محاولة نعدّل الموديل عشان نطلّع رقم أحسن أو أوحش.
- الـsplit بيقسّم بالـhost، فالتقييم بيتقاس على مضيفين الموديل ما شافهمش.
- الـneighbourhood encoding معمول out-of-fold على الـtrain، زي الـnotebook بالظبط، عشان
  مايبقاش فيه leakage.
- الشبكة مش بتشتغل في الـdeployment ومش هتشتغل من غير ما حد يقرر كده.
