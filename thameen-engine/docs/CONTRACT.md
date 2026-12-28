# عقد المحرك مع الـ Backend (نسخة 1.4، 28/12/2026)

مبني على [دليل المشروع RE-01](https://impacthackathon.itida.gov.eg/tracks/RE-01) وردود الوزارة المنشورة فيه يوم 19/11 و10/12/2026.
أمثلة كاملة طالعة من المحرك نفسه في `docs/examples/`. أي تغيير في الأسماء بعد كده يتكتب هنا برقم نسخة جديد.

**الجديد في 1.4 (إضافات بس، ومفيش اسم اتغير):** حقل اختياري `known_sales` للأراضي (قسم 3.1)، وقيمة جديدة `appraiser_sales` في `data_basis`، و`appraiser` في `price_basis` (و`source_url` بتاعها null). والمزاد الفعلي في نفس المدينة بقى قبل متوسطات المدن القريبة (قسم 6).

**الجديد في 1.3 (إضافات بس، ومفيش اسم اتغير):** `market_indicators` في الرد الرئيسي (العرض والطلب)، وحالة جديدة `own_data` في `assumptions[].status` (رقم محسوب من بيانات المشروع). والسكني من غير موقع بقى بيتسعّر عند نقطة وسط إعلانات المدينة أو الحي.

**الجديد في 1.2 (إضافات بس، ومفيش اسم اتغير)، بعد مراجعة قرار 191 لسنة 2026:** `approaches` في كل قيمة، و`adjustment_pct` و`adjusted_price_per_m2` في كل حالة مثل، و14 خانة جديدة في `details`. وقاعدة المدن القريبة بقت أدق (قسم 6).

**الجديد في 1.1 (إضافات بس، ومفيش اسم اتغير):** `price_trend` في كل قيمة، و`same_compounds` في `price-trends`، و`details` في التقرير.

## 1) الوزارة طلبت إيه، وفين عندنا
| المطلوب في الدليل | فين |
|---|---|
| إدخال المحافظة والمنطقة والشارع والموقع والإطلالة والمساحة والنوع والاستخدام والخصائص المؤثرة | `POST /valuations`، جدول المدخلات تحت |
| القيمة السوقية **والإيجارية مع بعض وبنفس الأهمية** | `market_value` و`rental_value` في نفس الرد |
| القيمة الإيجارية هي المقابل **السنوي** | `rental_value.value_*` بالسنة، و`monthly` للعرض |
| أهم العوامل المؤثرة | `top_factors` |
| مصدر البيانات | `data_sources` |
| تاريخ التحديث | `data_as_of` لكل قيمة، و`data_updated_at` للنظام |
| مدى الموثوقية | `confidence` |
| عقارات مماثلة مع المتوسطات والنطاقات | `comparables` و`comparables_summary` و`area_prices` |
| لو حالات المثل مش كفاية: نوسّع لمناطق قريبة **خصائصها مشابهة** | `comparables_level` |
| لو البيانات مش كفاية: نرد بالأسباب | `status` و`reasons` |
| التقسيط يتحول لقيمة حالية | بيتعمل في `thameen-data` للوحدات اللي شروط سدادها معروفة (2,082 وحدة). متوسطات التجاري والإداري المنشورة لسه ما اتحولتش |
| خريطة بمتوسط سعر المتر لكل منطقة واستخدام | `GET /price-map` |
| اتجاه الأسعار في السنين اللي فاتت | `price_trend` للسكني: ديسمبر 2023 لـ 2026 |
| متابعة التغيرات والتحديث المستمر | `GET /price-trends` و`GET /data-status` |
| العربي أساسي، والإنجليزي مفضّل | كل النصوص `{ar, en}` |
| APIs للتكامل | كل المسارات دي |
| كل أنواع العقارات | الستة مغطيين في `use_type`، والحدود في قسم 6 |
| مش مطلوب حساب أي ضريبة | مفيش أي حقل ضريبة |

## 2) المسارات
كل مسار بينادي دالة واحدة:
```python
from thameen_engine.appraisal import Service
from thameen_engine.engine import InvalidProperty   # رجّعها 422
from thameen_engine.llm import write_report
service = Service()          # مرة واحدة لما السيرفر يفتح
```
| المسار (اقتراح) | الدالة | بيرجّع |
|---|---|---|
| `POST /api/v1/valuations` | `service.appraise(body)` | القيمتين وكل التفاصيل |
| `POST /api/v1/reports?lang=ar` | `write_report(appraisal, "ar", details=details)["text"]` | نص التقرير. `appraisal` هو رد `appraise` زي ما هو، و`details` بيانات الخبير (قسم 2.1) |
| `GET /api/v1/price-map?use_type&deal_type&level&city` | `service.price_map(...)` | المناطق وأسعارها |
| `GET /api/v1/price-map.geojson` | `service.price_geojson(...)` | نفس المناطق جاهزة للرسم على الخريطة |
| `GET /api/v1/price-trends?use_type&deal_type&city` | `service.price_trends(...)` | وسيط كل شهر |
| `GET /api/v1/data-status` | `service.data_status()` | آخر تحديث وعدد الأسعار لكل نوع |
| `GET /api/v1/options?city` | `service.options(city)` | قوايم الاختيار. من غير city: الأنواع والمحافظات. مع city: الأحياء والكمبوندات |

بعد التحديث اليومي نادي `service.refresh()`.

### 2.1) بيانات الخبير في التقرير: `details`
كلها اختيارية ونص. اللي ما يتبعتش بيتكتب مكانه "(يستكمله الخبير)". أي اسم تاني بيعمل `ValueError`، رجّعها 422.

بترتيب نموذج التقرير الاسترشادي في قرار 191 لسنة 2026 (الجديد في 1.2 عليه *):

- **الغلاف:** `company` الشركة المقيّمة*، `client` العميل، `owner` المالك*، `assignment_date` تاريخ التكليف*، `inspection_date` تاريخ المعاينة، `report_date` تاريخ الإصدار*، `report_no` رقم الإصدار*
- **نطاق العمل:** `purpose` الغرض، `intended_users` مستخدمو التقرير، `inspection_extent` مدى المعاينة*، `inspection_notes` وصف المعاينة، `information_limits` القيود على المعلومات*، `special_assumptions` فروض خاصة
- **العقار:** `ownership` حقوق الملكية، `legal_documents` المستندات القانونية*، `boundaries` الحدود*، `current_use` الاستخدام الحالي*، `best_use` أعلى وأفضل استخدام*
- **النتيجة والاعتماد:** `esg_factors` العوامل البيئية والاجتماعية والحوكمة*، `final_value` القيمة اللي يعتمدها الخبير وأسبابها*، `reviewer` المراجع الداخلي*، `appraiser` اسم الخبير، `qualifications` مؤهلاته، `registration_no` رقم القيد في الرقابة المالية

دي فيها بيانات شخصية: المحرك ما بيسجلهاش وما بيبعتهاش للنموذج اللغوي. تخزينها وصلاحياتها عند الـ Backend. ولازم نسخة من كل تقرير صادر تتحفظ 5 سنين على الأقل (`REPORT_STANDARDS.md`).

## 3) المدخلات: `POST /valuations`
المطلوب 3 حقول بس، والباقي اختياري. **أي اسم حقل مش في الجدول بيترفض بـ 422.**

| الحقل | مطلوب؟ | القيم | المصدر |
|---|---|---|---|
| use_type | **أيوه** | residential, commercial, office, industrial, hotel, land | الوزارة |
| city | **أيوه** | المدينة أو المنطقة، من `options()` | الوزارة |
| area_m2 | **أيوه** | رقم، 1 أو أكتر | الوزارة |
| governorate | لأ | لو اتبعتت لازم تطابق المدينة، ولو ما اتبعتتش المحرك بيكمّلها | الوزارة |
| district, street | لأ | نص | الوزارة |
| lat, lon | لأ | مع بعض. **بيدّوا موقع دقيق والمسافة لأقرب خدمات** | الوزارة |
| view | لأ | street, main_road, garden, water | الوزارة |
| subtype | لأ | السكني: من `options()`. الأرض: النشاط، زي "تجاري إداري" | الوزارة |
| year_built | لأ | سنة البناء | الوزارة |
| structural_condition | لأ | excellent, good, fair, poor | الوزارة |
| rooms, floor, total_floors | لأ | أرقام. **rooms مطلوب للفندق** | الوزارة |
| elevator | لأ | true, false | الوزارة |
| outdoor_area_m2 | لأ | رقم (جنينة أو تراس) | الوزارة |
| finishing | لأ | none, semi, full, luxury | الوزارة |
| utilities | لأ | قايمة من electricity, water, sewage, gas | الوزارة |
| features | لأ | نص: عناصر التميز والتجهيزات | الوزارة |
| annual_rent | لأ | الإيجار السنوي الفعلي، لو العقار مؤجر. مش للأرض (422) | إضافتنا |
| compound | لأ | الاسم زي ما هو في `options(city)`. **أكتر حقل بيفرق في السكني** | إضافتنا |
| bathrooms, furnished | لأ | رقم، و no / partly / yes | إضافتنا |
| building_age | لأ | بديل لـ year_built | إضافتنا |
| assumptions | لأ | تعديل المقيّم: cap_rate, vacancy, expense_ratio, adr, occupancy | إضافتنا |
| known_sales | لأ | للأرض بس: بيعات يعرفها المقيّم (قسم 3.1) | إضافتنا |

### 3.1) بيعات يعرفها المقيّم: `known_sales`
للأراضي اللي مالهاش أسعار عندنا. قايمة لحد 10 بيعات، وكل بيعة فيها 3 حقول مطلوبة بس:
```json
"known_sales": [{"price": 60000000, "area_m2": 600, "date": "2026-10-01"}]
```
- `price` السعر **الكلي** بالجنيه مش سعر المتر، و`date` بصيغة YYYY-MM-DD وفي آخر سنتين.
- أي حقل زيادة (زي اسم البايع أو المشتري) بيترفض بـ 422، عشان ما تدخلش بيانات شخصية. وكمان البيعة المكررة، أو سعر متر مش معقول.
- **لو الموديل ما ينفعش في المدينة:** القيمة = وسيط سعر المتر × المساحة، ومعاه أي مزاد فعلي عندنا في نفس المدينة. الموثوقية منخفضة دايمًا والنطاق واسع.
- **لو الموديل شغال في المدينة:** الرقم ما بيتغيرش، والفرق بيتكتب في `confidence.reasons`، والحقل بيظهر في `inputs_not_used`.
- الشاشة تطلب من المقيّم مستند يثبت كل بيعة، وتكتب إن النظام ما راجعهاش. المحرك ما بيسجلش البيعات في الـ log وما بيتعلمش منها.
- مثال كامل بأرقام **افتراضية**: `docs/examples/15_land_known_sales_*.json`.

## 4) الرد
**المستوى الأول:** `status`, `property` (البيانات زي ما اتفهمت), `location` (الإحداثيات و`nearest_km` لأقرب مترو وطريق رئيسي ومدرسة ومستشفى وجامعة ومول وحديقة ومنطقة صناعية), `market_value`, `rental_value`, `model_version`, `data_updated_at`, `valued_at`, `disclaimer`.

`status`:
- `ok`: القيمتين موجودين.
- `partial`: قيمة واحدة بس، والتانية سببها في `reasons`.
- `insufficient_data`: ولا واحدة. **رجّعه 200 مش خطأ**، والشاشة تعرض الأسباب.

**`market_value` و`rental_value` نفس الشكل بالظبط:**

| الحقل | معناه |
|---|---|
| status | ok أو insufficient_data |
| kind, currency, period | النوع، و EGP، و year للإيجار أو null للبيع |
| value_low, value_mid, value_high | القيمة كلها بالجنيه. **الإيجار سنوي** |
| price_per_m2 | سعر المتر. **في الإيجار سنوي، وكمان في حالات المثل والأسعار المنشورة** |
| monthly | للإيجار بس: نفس الأرقام على 12 |
| confidence | `level` (high, medium, low) و`label` و`reasons` |
| method | hedonic_model (موديل)، income (إيجار فعلي أو غرف فندق)، published_prices (أسعار منشورة)، yield (مشتقة من القيمة التانية بمعدل العائد) |
| data_basis | real, published_averages, appraiser_sales (بيعات المقيّم), published_assumptions, synthetic |
| data_as_of | آخر تاريخ أسعار مستخدم. **اعرضه جنب القيمة** |
| top_factors | `name` و`effect_pct` (تأثير العامل في الموديل)، أو `range_pct` (القيمة بتنزل وتطلع قد إيه لو الافتراض اتغير). واحد فيهم بيكون null، وممكن الاتنين |
| comparables | لحد 5: city, district, compound, subtype, area_m2, price_per_m2, price_basis, date, similarity, distance_km, source_url |
| comparables_level | h3 (نفس الخلية)، area (نفس المدينة)، neighbours (مدن قريبة)، none، أو null |
| comparables_summary | لحالات المثل المعروضة: count, mean, median, min, max, p10, p90 |
| area_prices | متوسط ونطاق المنطقة كلها: نفس الأرقام ومعاها scope (compound, district, city) و from و to |
| published_prices | أسعار منشورة للمراجعة، بمصدرها وتاريخها |
| data_sources | name, url, price_basis, records, latest_date |
| assumptions | كل افتراض: low, mid, high, status, source_url, note |
| inputs_not_used | **حقول اتبعتت وما أثرتش على الرقم**، لأن مفيش بيانات تقيس تأثيرها |
| price_trend | للسكني بس، وغيره null: scope (city أو all_cities), city, from, to, change_pct, typical_range_pct (نص المجموعات بين الرقمين), groups, source_url, note. **مؤشر للعرض، وما دخلش في القيمة** |
| approaches | 3 صفوف بالترتيب: market, income, cost. كل صف: approach, role, value_low, value_mid, value_high, difference_pct, within_range (قيمة المراجعة جوه نطاق التقدير ولا لأ), income, note. **role:** basis (القيمة مبنية عليه)، check (للمراجعة بس، وما بيغيرش القيمة)، not_used. **income** (جدول الدخل): gross_income, vacancy_allowance, operating_expenses, net_operating_income, cap_rate، أو null. ده جدول التوفيق بين الأساليب في النموذج الرسمي |
| comparables[].adjustment_pct و adjusted_price_per_m2 | تعديل سعر المثيل بفرق الخصائص حسب الموديل، والسعر بعد التعديل. null لو القيمة مش من الموديل |
| reasons | أسباب عدم وجود قيمة |
| market_indicators (في الرد الرئيسي مش جوه القيمة) | العرض والطلب من تقرير منشور: name, value, unit (units, m2, rooms, pct), period, area, source, source_url. للقاهرة الكبرى بس، وفاضية لغيرها. **للعرض، وما دخلتش في القيمة** |

`price_basis`: asking (إعلان)، gov_offer (طرح حكومي)، realized (مزاد أو عقد)، market_avg (متوسط منشور).

**الخريطة:** كل منطقة فيها zone_id, governorate, city, district, count, mean, **median (ده اللي يتلوّن على الخريطة)**, min, max, p10, p90, dispersion_pct (التشتت: الأقل يعني المنطقة متجانسة أكتر), price_class (من 1 للأرخص لـ 5 للأغلى), lat, lon, h3_cells, latest_date, price_basis, source_urls. المنطقة اللي فيها أقل من 5 أسعار حقيقية ما بتظهرش.

## 5) قواعد لازم الشاشة تلتزم بيها
1. جملة `disclaimer` تظهر مع كل تقدير.
2. لو `data_basis = "synthetic"` لازم يتكتب "بيانات تجريبية". ده بيحصل بس لو ناديت `appraise(body, allow_synthetic=True)`، وهو لتجربة الشاشات.
3. ما تعرضش رقم من غير `confidence` و`data_as_of`.
4. لو `inputs_not_used` مش فاضية، قول للمستخدم إنها اتسجلت وما أثرتش.
5. `appraise` بيسجل كل تقدير في `logs/audit.jsonl` من غير الشارع ولا أي نص حر. اسم المستخدم والصلاحيات مسؤولية الـ Backend.

## 6) الموجود دلوقتي لكل نوع
| النوع | القيمة السوقية | القيمة الإيجارية |
|---|---|---|
| سكني | موديل (أسعار إعلانات) | موديل (أسعار إعلانات) |
| أرض | موديل | مشتقة: إيجار أول سنة 5% من سعر الأرض ([قاعدة هيئة التنمية الصناعية المنشورة](https://www.masrawy.com/news/news_economy/details/2026/12/18/3095882/)). منشورة للأراضي الصناعية، وتطبيقها على باقي الأنشطة افتراض من الفريق ومكتوب في الرد |
| تجاري | موديل (أسعار إعلانات)، أو أسعار منشورة | موديل (أسعار إعلانات)، أو مشتقة |
| إداري | موديل (أسعار إعلانات)، أو أسعار منشورة | موديل (أسعار إعلانات)، أو أسعار منشورة أو مشتقة |
| صناعي | موديل (أسعار إعلانات)، أو أسعار مزادات منشورة أو مشتقة | موديل (أسعار إعلانات)، أو إيجارات مخازن معلنة |
| فندقي | طريقة الدخل، لازم `rooms` | مشتقة |

**الفندقي:** سعر الليلة والإشغال المنشورين من فنادق كبيرة أو راقية. الشاشة تطلب من المقيّم الرقمين الفعليين وتبعتهم في `assumptions` (`adr` و`occupancy`). من غيرهم القيمتين بيرجعوا عادي، ومعاهم تنبيه في `confidence.reasons`.

**المدن القريبة (سكني وأراضي):** لو المدينة فيها أقل من 3 أسعار، الموديل بيستخدم المدن القريبة بس لو مستوى أسعارها مش بعيد (من النص للضعف). الأراضي بتتقارن بأسعار أراضي بس، ولو مفيش دليل على التشابه الرد `insufficient_data` بالسبب. **لو الموديل ما ينفعش، وفي المدينة نفسها مزاد أرض فعلي (`realized`)، بيتاخد هو قبل متوسطات المدن القريبة** (زي الجمالية وشبرا الخيمة). الرد بيبقى `published_prices` و`comparables_level` = area، بموثوقية منخفضة ونطاق واسع محسوب من فروق أسعار الأراضي جوه المدينة الواحدة. أسماء الحقول ما اتغيرتش. في السكني، لو التشابه مش معروف الرد بيقول ده في `confidence.reasons`.

التجاري والإداري والصناعي بيستخدموا الموديل لو المدينة فيها 3 إعلانات أو أكتر من نفس النوع. أقل من كده بيرجعوا للأسعار المنشورة في المدينة، أو في مدينة قريبة أسعارها مشابهة. غير كده الرد `insufficient_data`. لو سعر بيع التجاري أو الإداري المشتق من الإيجار طلع أقل من السكني في نفس المدينة، أو مفيش سكني نقارن بيه، بيرجع `insufficient_data` بالسبب، إلا لو المقيّم دخّل `cap_rate`. وأي رقم مش من موديل موثوقيته **منخفضة** دايمًا، وكذلك موديلات التجاري والصناعي.

**ابعتوا `lat` و`lon` أو `compound` كل ما ينفع.** من غيرهم السعر بيتحسب عند نقطة وسط إعلانات المنطقة، والرد بيقول ده في `confidence.reasons`. لو `subtype` أو `bathrooms` ناقصين في السكني، بنفترض الشائع في نفس المساحة وبنقول ده في الأسباب، فالأحسن الشاشة تطلبهم. `subtype` للتجاري: محل، مطعم، كافيه، معارض. للإداري: مكتب إداري، عيادة، مركز طبي. للصناعي: مصنع، مخزن.

المنطقة في الخريطة دلوقتي هي الحي. لما متخصص GIS يسلّم المناطق المتجانسة، حدودها هتتغير و**أسماء الحقول هتفضل زي ما هي**.
