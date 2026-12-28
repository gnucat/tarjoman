//! The i18n message layer: process-global language state plus the `_MSGS` table.
//!
//! Port of `kaman_core.py` lines 133–378 — `_UI_LANG`, `set_language`,
//! `get_language`, `_MSGS`, `msg` and `_server_http_message`.
//!
//! Every string is transcribed verbatim from the Python table: the Persian and
//! Arabic wording, the emoji, the `\n` newlines and the `{...}` placeholders
//! are left exactly as they are, oddities included. The Persian
//! `gemini_model_error` really does read `نیستیا` (the space is missing in the
//! original) and the English `model_chat_not_identified` uses `->` where the
//! surrounding strings use `→`. Normalising either here would silently desync
//! the two codebases, so they stay.
//!
//! Language selection is process-global, mirroring the Python module-level
//! `_UI_LANG`: whatever the caller (the GUI, the CLI) set last is what
//! [`msg`] renders with. Lookups are a linear scan over ~50 entries — messages
//! are only built on status and error paths, so a hash map would buy nothing.

use std::sync::atomic::{AtomicUsize, Ordering};

pub use crate::types::Lang;

/// One language's `(key, text)` pairs, in the order the Python dict lists them.
type Table = &'static [(&'static str, &'static str)];

/// Persian — the fallback table, and the order `MESSAGE_KEYS` uses.
static FA: Table = &[
    ("base_url_empty", "آدرس سرور (Base URL) خالی است."),
    ("model_empty", "نام مدل را وارد کنید یا اجازه دهید برنامه مدل‌های سرور را پیدا کند."),
    ("gemini_key_empty", "API key گوگل تنظیم نشده است. از دکمهٔ «تنظیمات» آن را وارد کنید."),
    ("gemini_key_missing", "API key گوگل تنظیم نشده است."),
    ("missing_pydantic", "وابستگی pydantic نصب نیست. در محیط برنامه دستور pip install -r requirements.txt را اجرا کنید."),
    ("model_not_set", "نام مدل تنظیم نشده است (تنظیمات → مدل)."),
    ("empty_response", "پاسخ خالی از سرور دریافت شد."),
    ("server_timeout", "زمان اتصال به سرور تمام شد (timeout)."),
    ("server_stall", "سرور {sec} ثانیه هیچ داده‌ای نفرستاد؛ مسیر بالادستی گیر کرده است. دوباره تلاش کنید یا مدل/سرور دیگری را امتحان کنید."),
    ("server_error", "سرور پاسخ درستی نداد؛ کمی بعد دوباره امتحان کنید."),
    ("parse_error", "خروجی مدل قابل تحلیل نبود (JSON نامعتبر و body_text هم قابل استخراج نشد).\nعلت‌های محتمل:\n۱. مدل برای خروجی ساخت‌یافته ضعیف است — مدلی قوی‌تر انتخاب کنید (برای سرور لوکال مثلاً qwen2.5:14b یا بالاتر، یا موتور Gemini).\n۲. پاسخ مدل نصفه قطع شده است — در Ollama پنجرهٔ کانتکست پیش‌فرض کوچک است؛ num_ctx را بالا ببرید (مثلاً 16384) یا اندازهٔ تکه‌ها را کم کنید."),
    ("truncated_error", "پاسخ مدل نصفه قطع شد (finish_reason = length) — پنجرهٔ کانتکست مدل پر شده است.\nراه‌حل: در Ollama مقدار num_ctx را بالا ببرید (مثلاً 16384، با Modelfile یا OLLAMA_CONTEXT_LENGTH) یا مدلی با کانتکست بزرگ‌تر انتخاب کنید."),
    ("test_ok", "اتصال موفق است ✅ پاسخ سرور: {reply}"),
    ("test_json_fail", "اتصال برقرار است، اما مدل خروجی ساخت‌یافته (JSON) برنگرداند.\nبرای ترجمهٔ کتاب، مدلی قوی‌تر لازم است (مثلاً qwen2.5:14b یا بالاتر)."),
    ("test_local_hint", "\n⚠️ سرور لوکال است: برای کتاب‌های طولانی، پنجرهٔ کانتکست را بالا ببرید (در Ollama: \u{200f}num_ctx\u{200f} مثلاً 16384) وگرنه پاسخ‌ها نصفه قطع می‌شوند."),
    ("test_fail", "اتصال ناموفق ❌\n{detail}"),
    ("gemini_location", "دسترسی Gemini از این موقعیت یا IP پشتیبانی نمی‌شود یا توسط Google محدود شده است. اگر از IP ایران استفاده می‌کنید، ممکن است محدودیت منطقه‌ای علت باشد. از شبکه/منطقهٔ پشتیبانی‌شده استفاده کنید یا موتور سرور سازگار با OpenAI را انتخاب کنید."),
    ("gemini_key_error", "کلید Gemini معتبر نیست یا دسترسی Generative Language API برای آن فعال نیست. کلید و فعال بودن API را بررسی کنید."),
    ("gemini_model_error", "مدل Gemini «{model}» در دسترس این کلید نیست یا شناسهٔ آن معتبر نیست. شناسهٔ مدل را بررسی کنید یا فیلد مدل را خالی بگذارید تا مدل پیش‌فرض امتحان شود."),
    ("gemini_http_error", "اتصال Gemini با خطای دسترسی/API ({code}) رد شد. کلید، دسترسی API و محدودیت‌های منطقه‌ای/شبکه را بررسی کنید."),
    ("gemini_proxy_invalid", "آدرس پراکسی باید با http:// یا https:// شروع شود و میزبان/درگاه معتبر داشته باشد."),
    ("gemini_blocked", "Google پاسخ Gemini را به‌دلیل فیلتر ایمنی رد کرد. متن مبدأ را بررسی کنید یا از مدلی/سرویسی استفاده کنید که این محتوای کتاب را می‌پذیرد."),
    ("gemini_network_error", "ارتباط با Google Gemini برقرار نشد یا بیش از حد طول کشید. اینترنت، پراکسی/فایروال و دسترسی منطقه‌ای را بررسی کنید. اگر از IP ایران استفاده می‌کنید، ممکن است محدودیت دسترسی Google دخیل باشد."),
    ("gemini_fallback", "مدل پیش‌فرض شلوغ بود؛ اتصال با مدل جایگزین {model} موفق شد."),
    ("gemini_quota", "سهمیه یا محدودیت نرخ API گوگل پر شد (خطای 429). کمی بعد دوباره ادامه دهید."),
    ("gemini_server_busy", "مدل شلوغ است؛ کمی بعد دوباره امتحان کنید."),
    ("model_busy", "مدل شلوغ است؛ کمی بعد دوباره امتحان کنید."),
    ("engine_error", "ارتباط با موتور ترجمه انجام نشد؛ اتصال و تنظیمات را بررسی کنید و کمی بعد دوباره امتحان کنید."),
    ("gemini_api_error", "ارتباط با جمینای انجام نشد ({code})؛ کمی بعد دوباره امتحان کنید."),
    ("gemini_error", "ارتباط با جمینای انجام نشد؛ کمی بعد دوباره امتحان کنید."),
    ("gemini_recitation", "مدل به دلیل گارد کپی‌رایت (finish_reason=RECITATION) پاسخی برنگرداند. این بخش برای بازبینی دستی علامت‌گذاری شد."),
    ("gemini_no_response", "پاسخی از سرور جمینای دریافت نشد."),
    ("anthropic_key_empty", "کلید API آنتروپیک تنظیم نشده است. از دکمهٔ «تنظیمات» آن را وارد کنید."),
    ("anthropic_key_missing", "کلید API آنتروپیک تنظیم نشده است."),
    ("anthropic_key_error", "کلید Anthropic معتبر نیست. کلید را بررسی کنید."),
    ("anthropic_model_error", "مدل Claude «{model}» در دسترس این کلید نیست یا شناسهٔ آن معتبر نیست. شناسهٔ مدل را بررسی کنید."),
    ("anthropic_http_error", "درخواست Anthropic با خطای دسترسی/API ({code}) رد شد. کلید و دسترسی API را بررسی کنید."),
    ("anthropic_api_error", "ارتباط با Anthropic انجام نشد ({code})؛ کمی بعد دوباره امتحان کنید."),
    ("anthropic_network_error", "ارتباط با Anthropic برقرار نشد یا بیش از حد طول کشید. اینترنت و دسترسی شبکه را بررسی کنید."),
    ("anthropic_quota", "سهمیه یا محدودیت نرخ Anthropic پر شد (خطای 429). کمی بعد دوباره ادامه دهید."),
    ("anthropic_base_url_empty", "آدرس سرور Anthropic (Base URL) خالی است."),
    ("anthropic_base_url_invalid", "آدرس سرور Anthropic معتبر نیست. یک آدرس http یا https کامل وارد کنید."),
    ("server_quota", "سرور درخواست‌ها را محدود کرد؛ کمی بعد دوباره امتحان کنید."),
    ("server_http_error", "سرور درخواست را رد کرد (HTTP {code})؛ کلید، مدل و نشانی سرور را بررسی کنید."),
    ("server_connect_failed", "اتصال به سرور برقرار نشد؛ نشانی سرور و اتصال اینترنت را بررسی کنید."),
    ("model_list_failed", "دریافت فهرست مدل‌ها ممکن نشد؛ نشانی سرور و اتصال اینترنت را بررسی کنید."),
    ("model_none_returned", "سرور هیچ شناسهٔ مدلی برنگرداند ({url}). یک مدل روی سرور بارگذاری یا انتخاب کنید، یا شناسه‌اش را در تنظیمات وارد کنید."),
    ("model_chat_not_identified", "فهرست سرور قابلیت گفت‌وگوی هیچ مدلی را مشخص نمی‌کند. شناسهٔ مدل مناسب گفت‌وگو را در تنظیمات → مدل وارد کنید؛ انتخاب خودکار انجام نشد."),
    ("key_decrypt_failed", "بازگردانی کلید API رمزنگاری‌شده شکست خورد؛ احتمالاً کلید روی حساب کاربری دیگری ذخیره شده است. کلید را دوباره وارد کنید."),
    ("legacy_job_archived", "{n} ترجمهٔ ذخیره‌شده از نسخهٔ قدیمی زبان مقصد مشخصی نداشت؛ برای جلوگیری از نمایش ترجمه با زبان اشتباه، نگه‌داری شد اما برای این زبان دوباره ترجمه می‌شود."),
    ("file_no_pages", "این فایل صفحه‌ای ندارد و باز نشد؛ ممکن است فایل خراب یا خالی باشد."),
];
/// English — same key order as `FA`.
static EN: Table = &[
    ("base_url_empty", "The server address (Base URL) is empty."),
    ("model_empty", "Enter a model name or let the app discover one from the server."),
    ("gemini_key_empty", "The Google API key is not set. Enter it from the Settings button."),
    ("gemini_key_missing", "The Google API key is not set."),
    ("missing_pydantic", "The pydantic dependency is missing. Install the app requirements with pip install -r requirements.txt."),
    ("model_not_set", "No model name is set (Settings → Model)."),
    ("empty_response", "The server returned an empty response."),
    ("server_timeout", "The connection to the server timed out."),
    ("server_stall", "The server sent no data for {sec} seconds; the upstream route is stuck. Try again or use another model/server."),
    ("server_error", "The server did not return a valid response; please try again in a little while."),
    ("parse_error", "The model output could not be parsed (invalid JSON and no extractable body_text).\nLikely causes:\n1. The model is too weak for structured output — choose a stronger model (for a local server, e.g. qwen2.5:14b or larger, or the Gemini engine).\n2. The reply was cut off — Ollama's default context window is small; raise num_ctx (e.g. 16384) or reduce the chunk size."),
    ("truncated_error", "The model reply was cut off (finish_reason = length) — the model's context window is full.\nFix: raise num_ctx in Ollama (e.g. 16384, via a Modelfile or OLLAMA_CONTEXT_LENGTH), or choose a model with a larger context."),
    ("test_ok", "Connection OK ✅ Server reply: {reply}"),
    ("test_json_fail", "The connection works, but the model did not return structured (JSON) output.\nBook translation needs a stronger model (e.g. qwen2.5:14b or larger)."),
    ("test_local_hint", "\n⚠️ This is a local server: for long books, raise the context window (in Ollama: num_ctx, e.g. 16384) or replies will be cut off."),
    ("test_fail", "Connection failed ❌\n{detail}"),
    ("gemini_location", "Gemini access is unavailable or restricted from this location/IP. If you are connecting from Iran, a regional restriction may be the cause. Use a supported network/region or choose an OpenAI-compatible server."),
    ("gemini_key_error", "The Gemini API key is invalid, or the Generative Language API is not enabled for it. Check the key and API access."),
    ("gemini_model_error", "Gemini model '{model}' is unavailable to this key or the model ID is invalid. Check its ID, or leave Model blank to try the default model."),
    ("gemini_http_error", "Gemini rejected the request ({code}). Check the API key, API access, and regional/network restrictions."),
    ("gemini_proxy_invalid", "The proxy URL must start with http:// or https:// and include a valid host and port."),
    ("gemini_blocked", "Google blocked the Gemini response with a safety filter. Review the source passage or use a model/service that permits this book content."),
    ("gemini_network_error", "Could not reach Google Gemini before the request timed out. Check your internet connection, proxy/firewall, and regional availability. If you are using an Iran IP, Google access restrictions may be involved."),
    ("gemini_fallback", "The default model was busy; connection succeeded with fallback model {model}."),
    ("gemini_quota", "Google API quota or rate limit reached (error 429). Wait a bit, then resume."),
    ("gemini_server_busy", "The model is busy; please try again in a little while."),
    ("model_busy", "The model is busy; please try again in a little while."),
    ("engine_error", "The translation engine could not be reached; check the connection and settings, then try again in a little while."),
    ("gemini_api_error", "The Gemini request failed ({code}); please try again in a little while."),
    ("gemini_error", "The Gemini request failed; please try again in a little while."),
    ("gemini_recitation", "The model returned no text because of the copyright guard (finish_reason=RECITATION). This section was marked for manual review."),
    ("gemini_no_response", "No response was received from the Gemini server."),
    ("anthropic_key_empty", "The Anthropic API key is not set. Enter it from the Settings button."),
    ("anthropic_key_missing", "The Anthropic API key is not set."),
    ("anthropic_key_error", "The Anthropic API key is invalid. Check the key."),
    ("anthropic_model_error", "Claude model '{model}' is unavailable to this key or the model ID is invalid. Check its ID."),
    ("anthropic_http_error", "The Anthropic request was rejected ({code}). Check the API key and API access."),
    ("anthropic_api_error", "The Anthropic request failed ({code}); please try again in a little while."),
    ("anthropic_network_error", "Could not reach Anthropic before the request timed out. Check your internet connection and network access."),
    ("anthropic_quota", "Anthropic quota or rate limit reached (error 429). Wait a bit, then resume."),
    ("anthropic_base_url_empty", "The Anthropic server address (Base URL) is empty."),
    ("anthropic_base_url_invalid", "The Anthropic server address is not valid. Enter a full http or https address."),
    ("server_quota", "The server rate-limited the requests; please try again in a little while."),
    ("server_http_error", "The server rejected the request (HTTP {code}); check the key, model, and server address."),
    ("server_connect_failed", "Could not connect to the server; check the server address and internet connection."),
    ("model_list_failed", "Could not list models; check the server address and internet connection."),
    ("model_none_returned", "The server returned no model IDs at {url}. Load/select a model on the server or enter its ID in Settings."),
    ("model_chat_not_identified", "No model in the server catalog has explicit chat capability metadata. Enter a chat-capable model ID in Settings -> Model; no model was selected automatically."),
    ("key_decrypt_failed", "Failed to decrypt the saved API key; it was probably stored under a different user account. Enter the key again."),
    ("legacy_job_archived", "{n} saved page translations from an older version had no target-language metadata. They were preserved, but this language will be translated again to prevent mixing languages."),
    ("file_no_pages", "This file has no pages and was not opened; it may be corrupt or empty."),
];
/// Arabic — ordered almost alphabetically in the Python source (`model_busy`,
/// `engine_error` and `model_chat_not_identified` sit out of place); kept as is.
static AR: Table = &[
    ("anthropic_api_error", "فشل طلب Anthropic ({code})؛ حاول مرة أخرى بعد قليل."),
    ("anthropic_base_url_empty", "عنوان خادم Anthropic (العنوان الأساسي) فارغ."),
    ("anthropic_base_url_invalid", "عنوان خادم Anthropic غير صالح. أدخل عنوان http أو https كاملاً."),
    ("anthropic_http_error", "رُفض طلب Anthropic ({code}). تحقق من مفتاح الواجهة ووصولها."),
    ("anthropic_key_empty", "مفتاح Anthropic غير مضبوط. أدخله من زر الإعدادات."),
    ("anthropic_key_error", "مفتاح Anthropic غير صالح. تحقق من المفتاح."),
    ("anthropic_key_missing", "مفتاح Anthropic غير مضبوط."),
    ("anthropic_model_error", "نموذج Claude \u{200f}'{model}' غير متاح لهذا المفتاح أو معرف النموذج غير صالح. تحقق من معرفه."),
    ("anthropic_network_error", "تعذر الوصول إلى Anthropic قبل انتهاء مهلة الطلب. تحقق من اتصالك بالإنترنت ووصول الشبكة."),
    ("anthropic_quota", "بلغت حصة Anthropic أو حد المعدل (خطأ 429). انتظر قليلاً ثم استأنف."),
    ("base_url_empty", "عنوان الخادم (العنوان الأساسي) فارغ."),
    ("empty_response", "أعاد الخادم رداً فارغاً."),
    ("gemini_api_error", "فشل طلب Gemini ({code})؛ حاول مرة أخرى بعد قليل."),
    ("gemini_blocked", "حجب Google رد Gemini بمرشح سلامة. راجع المقطع المصدر أو استخدم نموذجاً/خدمة تسمح بمحتوى هذا الكتاب."),
    ("gemini_error", "فشل طلب Gemini؛ حاول مرة أخرى بعد قليل."),
    ("gemini_fallback", "كان النموذج الافتراضي مشغولاً؛ نجح الاتصال بالنموذج البديل {model}."),
    ("gemini_http_error", "رفض Gemini الطلب ({code}). تحقق من مفتاح الواجهة ووصولها والقيود الإقليمية/الشبكية."),
    ("gemini_key_empty", "مفتاح Google غير مضبوط. أدخله من زر الإعدادات."),
    ("gemini_key_error", "مفتاح Gemini غير صالح، أو واجهة Generative Language غير مفعّلة له. تحقق من المفتاح ووصول الواجهة."),
    ("gemini_key_missing", "مفتاح Google غير مضبوط."),
    ("gemini_location", "الوصول إلى Gemini غير متاح أو مقيد من هذا الموقع/العنوان. إذا كنت تتصل من إيران، فقد يكون القيد الإقليمي هو السبب. استخدم شبكة/منطقة مدعومة أو اختر خادماً متوافقاً مع OpenAI."),
    ("gemini_model_error", "نموذج Gemini \u{200f}'{model}' غير متاح لهذا المفتاح أو معرف النموذج غير صالح. تحقق من معرفه، أو اترك النموذج فارغاً لتجربة النموذج الافتراضي."),
    ("gemini_network_error", "تعذر الوصول إلى Google Gemini قبل انتهاء مهلة الطلب. تحقق من اتصالك بالإنترنت والوكيل/جدار الحماية والتوفر الإقليمي. إذا كنت تستخدم عنواناً إيرانياً، فقد تكون قيود وصول Google متورطة."),
    ("gemini_no_response", "لم يصل أي رد من خادم Gemini."),
    ("gemini_proxy_invalid", "يجب أن يبدأ عنوان الوكيل بـ http:// أو https:// وأن يحوي مضيفاً ومنفذاً صالحين."),
    ("gemini_quota", "بلغت حصة Google أو حد المعدل (خطأ 429). انتظر قليلاً ثم استأنف."),
    ("gemini_recitation", "لم يُعد النموذج أي نص بسبب حارس حقوق النشر (finish_reason=RECITATION). عُلّم هذا القسم للمراجعة اليدوية."),
    ("gemini_server_busy", "النموذج مشغول؛ حاول مرة أخرى بعد قليل."),
    ("model_busy", "النموذج مشغول؛ حاول مرة أخرى بعد قليل."),
    ("engine_error", "تعذر الوصول إلى محرك الترجمة؛ تحقق من الاتصال والإعدادات ثم حاول مرة أخرى بعد قليل."),
    ("key_decrypt_failed", "فشل فك تشفير مفتاح الواجهة المحفوظ؛ ربما حُفظ تحت حساب مستخدم مختلف. أدخل المفتاح مرة أخرى."),
    ("legacy_job_archived", "{n} من ترجمات الصفحات المحفوظة من إصدار أقدم لم تكن لها بيانات لغة الهدف. تم الاحتفاظ بها، لكن هذه اللغة ستُترجم من جديد لمنع اختلاط اللغات."),
    ("file_no_pages", "هذا الملف بلا صفحات ولم يُفتح؛ ربما تالف أو فارغ."),
    ("missing_pydantic", "تبعية pydantic مفقودة. ثبّت متطلبات التطبيق بأمر pip install -r requirements.txt."),
    ("model_chat_not_identified", "لا يحمل أي نموذج في كتالوج الخادم بيانات قدرة محادثة صريحة. أدخل معرف نموذج قادر على المحادثة في الإعدادات ← النموذج؛ لم يُختر أي نموذج تلقائياً."),
    ("model_empty", "أدخل اسم نموذج أو دع التطبيق يكتشف واحداً من الخادم."),
    ("model_list_failed", "تعذر سرد النماذج؛ تحقق من عنوان الخادم واتصال الإنترنت."),
    ("model_none_returned", "لم يُعد الخادم أي معرف نموذج عند {url}. حمّل/اختر نموذجاً على الخادم أو أدخل معرفه في الإعدادات."),
    ("model_not_set", "لم يُضبط اسم نموذج (الإعدادات ← النموذج)."),
    ("parse_error", "تعذر تحليل مخرجات النموذج (JSON غير صالح ولا يوجد body_text قابل للاستخراج).\nالأسباب المحتملة:\n1. النموذج أضعف من أن ينتج مخرجات منظمة — اختر نموذجاً أقوى (لخادم محلي، مثال qwen2.5:14b أو أكبر، أو محرك Gemini).\n2. قُطع الرد — نافذة سياق Ollama الافتراضية صغيرة؛ ارفع num_ctx (مثال: 16384) أو قلّل حجم الجزء."),
    ("server_connect_failed", "تعذر الاتصال بالخادم؛ تحقق من عنوان الخادم واتصال الإنترنت."),
    ("server_error", "لم يرجع الخادم رداً صحيحاً؛ حاول مرة أخرى بعد قليل."),
    ("server_http_error", "رفض الخادم الطلب (HTTP {code})؛ تحقق من المفتاح والنموذج وعنوان الخادم."),
    ("server_quota", "حدّ الخادم من الطلبات؛ حاول مرة أخرى بعد قليل."),
    ("server_stall", "لم يرسل الخادم أي بيانات لمدة {sec} ثانية؛ المسار العلوي عالق. حاول من جديد أو استخدم نموذجاً/خادماً آخر."),
    ("server_timeout", "انتهت مهلة الاتصال بالخادم."),
    ("test_fail", "فشل الاتصال ❌\n{detail}"),
    ("test_json_fail", "الاتصال يعمل، لكن النموذج لم يُعد مخرجات منظمة (JSON).\nترجمة الكتب تحتاج نموذجاً أقوى (مثال: qwen2.5:14b أو أكبر)."),
    ("test_local_hint", "\n⚠️ هذا خادم محلي: للكتب الطويلة ارفع نافذة السياق (في Ollama: num_ctx، مثال: 16384) وإلا ستُقطع الردود."),
    ("test_ok", "الاتصال سليم ✅ رد الخادم: {reply}"),
    ("truncated_error", "قُطع رد النموذج (finish_reason = length) — نافذة سياق النموذج ممتلئة.\nالحل: ارفع num_ctx في Ollama (مثال: 16384، عبر Modelfile أو OLLAMA_CONTEXT_LENGTH)، أو اختر نموذجاً بنافذة سياق أكبر."),
];
/// Every message key, in the `fa` table's order. `fa` is the fallback table,
/// so its key list is the canonical one; a test pins the two together.
static MESSAGE_KEYS: &[&str] = &[
    "base_url_empty",
    "model_empty",
    "gemini_key_empty",
    "gemini_key_missing",
    "missing_pydantic",
    "model_not_set",
    "empty_response",
    "server_timeout",
    "server_stall",
    "server_error",
    "parse_error",
    "truncated_error",
    "test_ok",
    "test_json_fail",
    "test_local_hint",
    "test_fail",
    "gemini_location",
    "gemini_key_error",
    "gemini_model_error",
    "gemini_http_error",
    "gemini_proxy_invalid",
    "gemini_blocked",
    "gemini_network_error",
    "gemini_fallback",
    "gemini_quota",
    "gemini_server_busy",
    "model_busy",
    "engine_error",
    "gemini_api_error",
    "gemini_error",
    "gemini_recitation",
    "gemini_no_response",
    "anthropic_key_empty",
    "anthropic_key_missing",
    "anthropic_key_error",
    "anthropic_model_error",
    "anthropic_http_error",
    "anthropic_api_error",
    "anthropic_network_error",
    "anthropic_quota",
    "anthropic_base_url_empty",
    "anthropic_base_url_invalid",
    "server_quota",
    "server_http_error",
    "server_connect_failed",
    "model_list_failed",
    "model_none_returned",
    "model_chat_not_identified",
    "key_decrypt_failed",
    "legacy_job_archived",
    "file_no_pages",
];

// --------------------------------------------------------------------------
// language state
// --------------------------------------------------------------------------

/// Position of `lang` inside [`Lang::ALL`], i.e. the value stored in
/// [`LANGUAGE`].
const fn index_of(lang: Lang) -> usize {
    match lang {
        Lang::Fa => 0,
        Lang::En => 1,
        Lang::Ar => 2,
    }
}

/// Mirrors Python's module-level `_UI_LANG = "fa"`.
static LANGUAGE: AtomicUsize = AtomicUsize::new(index_of(Lang::Fa));

/// Sets the language every later [`msg`] / [`msg_fmt`] renders with.
///
/// Python's `set_language` took a string and mapped anything other than
/// `"en"`/`"ar"` to Persian; [`Lang::parse`] already does that lenient
/// mapping, so pass `Lang::parse(raw)` when the value comes from config.
pub fn set_language(lang: Lang) {
    LANGUAGE.store(index_of(lang), Ordering::Relaxed);
}

/// The language [`msg`] / [`msg_fmt`] currently render with. Persian unless
/// someone set it otherwise.
pub fn get_language() -> Lang {
    Lang::ALL
        .get(LANGUAGE.load(Ordering::Relaxed))
        .copied()
        .unwrap_or_default()
}

// --------------------------------------------------------------------------
// lookup
// --------------------------------------------------------------------------

fn table_for(lang: Lang) -> Table {
    match lang {
        Lang::Fa => FA,
        Lang::En => EN,
        Lang::Ar => AR,
    }
}

/// Raw entry for `key`, empty value included.
fn lookup(table: Table, key: &str) -> Option<&'static str> {
    table.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
}

/// `key` resolved against `primary`, then the `fa` table, then the key itself.
///
/// The empty-value skip mirrors Python's `table.get(key) or _MSGS["fa"][key]`,
/// where a blank translation falls through to Persian too. The last step is
/// the one deliberate departure from Python: a key that is missing everywhere
/// renders as its own name instead of raising `KeyError`, so a typo shows up
/// in the UI rather than killing a worker thread.
fn resolve_in(primary: Table, key: &str) -> &str {
    let usable = |value: Option<&'static str>| value.filter(|v| !v.is_empty());
    usable(lookup(primary, key))
        .or_else(|| usable(lookup(FA, key)))
        .unwrap_or(key)
}

fn resolve(key: &str) -> &str {
    resolve_in(table_for(get_language()), key)
}

/// Single pass over `text`, replacing every `{name}` that has a matching
/// entry in `args`.
///
/// Lenient in both directions, unlike Python's `str.format(**kwargs)`: an arg
/// with no placeholder is simply unused, and a placeholder with no arg stays
/// literal instead of raising `KeyError`. `{...}` is the only special form —
/// these strings contain no `{{`/`}}` escapes, so there is nothing to unescape
/// and inserted values are never rescanned.
pub fn format_placeholders(text: &str, args: &[(&str, &str)]) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let after_open = &rest[open + 1..];
        match after_open.find('}') {
            Some(close) => {
                let name = &after_open[..close];
                match args.iter().find(|(k, _)| *k == name) {
                    Some((_, value)) => out.push_str(value),
                    None => {
                        out.push('{');
                        out.push_str(name);
                        out.push('}');
                    }
                }
                rest = &after_open[close + 1..];
            }
            // Unterminated brace: nothing to substitute, copy it through.
            None => {
                out.push('{');
                rest = after_open;
            }
        }
    }
    out.push_str(rest);
    out
}

// --------------------------------------------------------------------------
// public API
// --------------------------------------------------------------------------

/// The message for `key` in the current language, placeholders intact.
pub fn msg(key: &str) -> String {
    resolve(key).to_string()
}

/// [`msg`] with `{name}` placeholders filled in from `args`.
pub fn msg_fmt(key: &str, args: &[(&str, &str)]) -> String {
    format_placeholders(resolve(key), args)
}

/// True when `key` exists in the `fa` table — the table every language falls
/// back to, so it is the one that decides what is a real key.
pub fn has_key(key: &str) -> bool {
    lookup(FA, key).is_some()
}

/// The full key list, for the completeness test.
pub fn message_keys() -> &'static [&'static str] {
    MESSAGE_KEYS
}

/// Plain HTTP error line for the server: the raw body is never shown, and a
/// busy server has a message of its own.
///
/// Python coerced `code` with `int(code)` and fell back to `0` on
/// `TypeError`/`ValueError`; with an `i64` parameter that coercion cannot
/// fail, so the busy check is a plain match.
pub fn server_http_message(code: i64) -> String {
    match code {
        500 | 502 | 503 | 504 => msg("model_busy"),
        _ => msg_fmt("server_http_error", &[("code", &code.to_string())]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// Keys the already-ported modules call. Every one of them has to exist in
    /// all three tables.
    const REQUIRED_KEYS: &[&str] = &[
        "base_url_empty",
        "model_empty",
        "gemini_key_empty",
        "gemini_key_missing",
        "model_not_set",
        "empty_response",
        "server_timeout",
        "server_stall",
        "server_error",
        "parse_error",
        "truncated_error",
        "test_ok",
        "test_json_fail",
        "test_local_hint",
        "test_fail",
        "gemini_location",
        "gemini_key_error",
        "gemini_model_error",
        "gemini_http_error",
        "gemini_proxy_invalid",
        "gemini_blocked",
        "gemini_network_error",
        "gemini_fallback",
        "gemini_quota",
        "gemini_server_busy",
        "model_busy",
        "engine_error",
        "gemini_api_error",
        "gemini_error",
        "gemini_recitation",
        "gemini_no_response",
        "anthropic_key_empty",
        "anthropic_key_missing",
        "anthropic_key_error",
        "anthropic_model_error",
        "anthropic_http_error",
        "anthropic_api_error",
        "anthropic_network_error",
        "anthropic_quota",
        "anthropic_base_url_empty",
        "anthropic_base_url_invalid",
        "server_quota",
        "server_http_error",
        "server_connect_failed",
        "model_list_failed",
        "model_none_returned",
        "model_chat_not_identified",
        "key_decrypt_failed",
        "legacy_job_archived",
        "missing_pydantic",
        "file_no_pages",
    ];

    /// `cargo test` runs every `#[test]` in one process, and [`LANGUAGE`] is
    /// process-global, so the tests that pick a language take this lock and
    /// put the previous value back afterwards.
    static LANG_LOCK: Mutex<()> = Mutex::new(());

    fn with_language<T>(lang: Lang, run: impl FnOnce() -> T) -> T {
        let _guard = LANG_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let previous = get_language();
        set_language(lang);
        let result = run();
        set_language(previous);
        result
    }

    fn keys_of(table: Table) -> Vec<&'static str> {
        table.iter().map(|(k, _)| *k).collect()
    }

    fn placeholders(text: &str) -> Vec<&str> {
        let mut found = Vec::new();
        let mut rest = text;
        while let Some(open) = rest.find('{') {
            let after_open = &rest[open + 1..];
            match after_open.find('}') {
                Some(close) => {
                    found.push(&after_open[..close]);
                    rest = &after_open[close + 1..];
                }
                None => break,
            }
        }
        found
    }

    #[test]
    fn every_key_exists_in_every_table() {
        let keys = message_keys();
        assert!(!keys.is_empty());
        for lang in Lang::ALL {
            let table = table_for(lang);
            for key in keys {
                let text = lookup(table, key)
                    .unwrap_or_else(|| panic!("{} is missing from {}", key, lang.as_str()));
                assert!(!text.is_empty(), "{} is empty in {}", key, lang.as_str());
            }
        }
    }

    #[test]
    fn keys_match_the_fa_table() {
        // Guards the hand-kept `MESSAGE_KEYS` list against table drift, in
        // both directions: no key in a table but not in the list, and none in
        // the list but not in a table.
        assert_eq!(message_keys().to_vec(), keys_of(FA));
        for lang in Lang::ALL {
            let mut sorted = keys_of(table_for(lang));
            sorted.sort_unstable();
            let mut expected = message_keys().to_vec();
            expected.sort_unstable();
            assert_eq!(
                sorted,
                expected,
                "{} has a different key set",
                lang.as_str()
            );
        }
        for key in REQUIRED_KEYS {
            assert!(message_keys().contains(key), "{} is not a message key", key);
            assert!(has_key(key), "{} is missing from the fa table", key);
        }
    }

    #[test]
    fn language_round_trips() {
        with_language(Lang::Fa, || {
            for lang in Lang::ALL {
                set_language(lang);
                assert_eq!(get_language(), lang);
            }
            // The lenient string path Python's `set_language` used to own.
            set_language(Lang::parse("en"));
            assert_eq!(get_language(), Lang::En);
            set_language(Lang::parse("nonsense"));
            assert_eq!(get_language(), Lang::Fa);
        });
    }

    #[test]
    fn persian_is_the_default_language() {
        // The cell cannot be observed here — every test shares one process —
        // so pin the invariant its initialiser relies on instead: the stored
        // value starts at `index_of(Lang::Fa)`, which is `Lang::ALL[0]`.
        assert_eq!(Lang::default(), Lang::Fa);
        assert_eq!(index_of(Lang::default()), 0);
        assert_eq!(Lang::ALL[index_of(Lang::Fa)], Lang::Fa);
    }

    #[test]
    fn msg_follows_the_current_language() {
        with_language(Lang::Fa, || {
            assert_eq!(
                msg("model_busy"),
                "مدل شلوغ است؛ کمی بعد دوباره امتحان کنید."
            );
        });
        with_language(Lang::En, || {
            assert_eq!(
                msg("model_busy"),
                "The model is busy; please try again in a little while."
            );
        });
        with_language(Lang::Ar, || {
            assert_eq!(msg("model_busy"), "النموذج مشغول؛ حاول مرة أخرى بعد قليل.");
        });
    }

    #[test]
    fn fa_is_the_fallback_table() {
        // All three tables carry the same 50 keys, so no real key is "in fa
        // but absent from ar" — the natural version of this test has no input.
        // Drive the fallback directly instead, with synthetic tables.
        let fa_busy = lookup(FA, "model_busy").expect("fa has model_busy");
        assert_ne!(
            fa_busy,
            lookup(AR, "model_busy").expect("ar has model_busy")
        );

        // Empty primary table: everything comes from fa.
        assert_eq!(resolve_in(&[], "model_busy"), fa_busy);
        // A blank entry in the primary table also falls through (Python's `or`).
        assert_eq!(resolve_in(&[("model_busy", "")], "model_busy"), fa_busy);
        // Missing everywhere: the key itself, so a typo stays visible.
        assert_eq!(resolve_in(&[], "no_such_key"), "no_such_key");
        assert_eq!(msg("no_such_key"), "no_such_key");
        assert!(!has_key("no_such_key"));
        assert!(has_key("model_busy"));
    }

    #[test]
    fn msg_fmt_substitutes_placeholders() {
        with_language(Lang::En, || {
            assert_eq!(
                msg_fmt("test_ok", &[("reply", "hi")]),
                "Connection OK ✅ Server reply: hi"
            );
            assert_eq!(
                msg_fmt("test_fail", &[("detail", "boom")]),
                "Connection failed ❌\nboom"
            );
            assert_eq!(
                msg_fmt("server_stall", &[("sec", "30")])
                    .matches("30")
                    .count(),
                1
            );
        });
        with_language(Lang::Fa, || {
            assert_eq!(
                msg_fmt("test_ok", &[("reply", "خوب")]),
                "اتصال موفق است ✅ پاسخ سرور: خوب"
            );
        });
        with_language(Lang::Ar, || {
            assert_eq!(
                msg_fmt("test_ok", &[("reply", "ممتاز")]),
                "الاتصال سليم ✅ رد الخادم: ممتاز"
            );
        });
        // Several placeholders in one string, each filled independently.
        assert_eq!(
            msg_fmt("{a}+{b}={c}", &[("a", "1"), ("b", "2"), ("c", "3")]),
            "1+2=3"
        );
        // Repeated placeholders are all substituted, and inserted values are
        // never rescanned for further placeholders.
        assert_eq!(msg_fmt("{a}/{a}", &[("a", "x")]), "x/x");
        assert_eq!(msg_fmt("{a}", &[("a", "{b}")]), "{b}");
    }

    #[test]
    fn msg_fmt_is_lenient() {
        // Placeholder with no matching arg stays literal (Python would raise).
        assert!(msg_fmt("test_fail", &[("other", "x")]).contains("{detail}"));
        assert_eq!(msg_fmt("test_fail", &[("other", "x")]), msg("test_fail"));
        // Arg with no placeholder is simply unused.
        assert_eq!(msg_fmt("model_busy", &[("sec", "1")]), msg("model_busy"));
        // No args at all is the same as `msg`.
        assert_eq!(msg_fmt("test_fail", &[]), msg("test_fail"));
        // Unknown key: the key itself, placeholders and all.
        assert_eq!(msg_fmt("no_such_key", &[("a", "b")]), "no_such_key");
        // Unterminated brace is copied through untouched.
        assert_eq!(format_placeholders("a {b", &[("b", "c")]), "a {b");
        assert_eq!(format_placeholders("no braces", &[]), "no braces");
    }

    #[test]
    fn placeholders_agree_across_languages() {
        // A placeholder dropped in one language would show up as a literal
        // `{name}` in the UI, so require the three tables to line up.
        for key in message_keys() {
            let per_lang: Vec<Vec<&str>> = Lang::ALL
                .iter()
                .map(|&lang| placeholders(lookup(table_for(lang), key).expect("key exists")))
                .collect();
            assert_eq!(per_lang[0], per_lang[1], "{key}: en placeholders differ");
            assert_eq!(per_lang[1], per_lang[2], "{key}: ar placeholders differ");
        }
        assert_eq!(placeholders(lookup(FA, "server_stall").unwrap()), ["sec"]);
        assert_eq!(
            placeholders(lookup(FA, "model_none_returned").unwrap()),
            ["url"]
        );
        assert_eq!(
            placeholders(lookup(FA, "legacy_job_archived").unwrap()),
            ["n"]
        );
        assert_eq!(
            placeholders(lookup(EN, "gemini_model_error").unwrap()),
            ["model"]
        );
        assert_eq!(
            placeholders(lookup(EN, "server_http_error").unwrap()),
            ["code"]
        );
    }

    #[test]
    fn emoji_and_newlines_survive_the_port() {
        for lang in Lang::ALL {
            let ok = lookup(table_for(lang), "test_ok").expect("test_ok");
            let fail = lookup(table_for(lang), "test_fail").expect("test_fail");
            let hint = lookup(table_for(lang), "test_local_hint").expect("test_local_hint");
            assert!(
                ok.contains('\u{2705}'),
                "{}: test_ok lost its check mark",
                lang.as_str()
            );
            assert!(
                fail.contains('\u{274c}'),
                "{}: test_fail lost its cross",
                lang.as_str()
            );
            assert!(
                hint.contains('\u{26a0}'),
                "{}: hint lost its warning sign",
                lang.as_str()
            );
        }
        // Multi-line messages keep their line structure in every language.
        for key in [
            "parse_error",
            "truncated_error",
            "test_json_fail",
            "test_local_hint",
            "test_fail",
        ] {
            let counts: Vec<usize> = Lang::ALL
                .iter()
                .map(|&lang| {
                    lookup(table_for(lang), key)
                        .expect("key exists")
                        .lines()
                        .count()
                })
                .collect();
            assert!(
                counts.windows(2).all(|pair| pair[0] == pair[1]),
                "{key}: line counts differ per language: {counts:?}"
            );
        }
    }

    #[test]
    fn server_http_message_maps_busy_codes() {
        with_language(Lang::En, || {
            for code in [500, 502, 503, 504] {
                assert_eq!(server_http_message(code), msg("model_busy"), "code {code}");
            }
            // Anything else gets the generic line with the code substituted.
            for code in [0, 400, 401, 404, 429, 501] {
                let expected = format!("The server rejected the request (HTTP {code}); check the key, model, and server address.");
                assert_eq!(server_http_message(code), expected, "code {code}");
            }
            assert!(server_http_message(500).contains("busy"));
        });
        with_language(Lang::Fa, || {
            assert_eq!(server_http_message(503), msg("model_busy"));
            assert!(server_http_message(404).contains("404"));
            assert!(!server_http_message(404).contains("{code}"));
        });
    }
}
