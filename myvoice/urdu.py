"""Offline Urdu (Perso-Arabic script) → Devanagari transliteration.

XTTS-v2 has no Urdu, but it speaks Hindi, and spoken Urdu and Hindi are the same Hindustani language. MyVoice
therefore converts Urdu text to Devanagari and synthesises it with the Hindi model. In a test on a real user's
voice, Whisper transcribed the result back to Urdu with 3% character error.

Urdu script usually omits short vowels (zer/zabar/pesh), so conversion uses two layers:

1. A lexicon of high-frequency words with exact pronunciations. It covers most of everyday text.
2. Letter rules for other words: consonants with nukta (خ→ख़, ق→क़ …), aspirates (بھ→भ …), and vowel letters by
   position (initial ا→अ, medial ی→ी / final ی→ी, ے→े, medial و→ू / final و→ो …), plus ں→ं and hamza seats.

Diacritics are honoured when present, so a mispronounced word or name can be fixed by adding them:
حُذَیفہ → हुज़ैफ़ा (pesh gives उ, zabar before ی gives ऐ).
"""

from __future__ import annotations

import re
import unicodedata

# ----------------------------------------------------------------------------------------- characters
NUKTA = "़"
VIRAMA = "्"
ANUSVARA = "ं"

CONSONANTS = {
    "ب": "ब", "پ": "प", "ت": "त", "ٹ": "ट", "ث": "स", "ج": "ज", "چ": "च", "ح": "ह", "خ": "ख" + NUKTA,
    "د": "द", "ڈ": "ड", "ذ": "ज" + NUKTA, "ر": "र", "ڑ": "ड" + NUKTA, "ز": "ज" + NUKTA, "ژ": "ज" + NUKTA,
    "س": "स", "ش": "श", "ص": "स", "ض": "ज" + NUKTA, "ط": "त", "ظ": "ज" + NUKTA, "غ": "ग" + NUKTA,
    "ف": "फ" + NUKTA, "ق": "क" + NUKTA, "ک": "क", "گ": "ग", "ل": "ल", "م": "म", "ن": "न", "ہ": "ह", "ۃ": "त",
}
ASPIRATED = {
    "ب": "भ", "پ": "फ", "ت": "थ", "ٹ": "ठ", "ج": "झ", "چ": "छ", "د": "ध", "ڈ": "ढ", "ک": "ख", "گ": "घ",
    "ڑ": "ढ" + NUKTA,
}
MATRA = {"a": "", "aa": "ा", "i": "ि", "ii": "ी", "u": "ु", "uu": "ू", "e": "े", "ai": "ै", "o": "ो", "au": "ौ"}
INDEPENDENT = {"a": "अ", "aa": "आ", "i": "इ", "ii": "ई", "u": "उ", "uu": "ऊ", "e": "ए", "ai": "ऐ", "o": "ओ", "au": "औ"}

FATHA, KASRA, DAMMA, SUKUN, SHADDA = "َ", "ِ", "ُ", "ْ", "ّ"
FATHATAN, KASRATAN, DAMMATAN, SUPERSCRIPT_ALEF, TATWEEL = "ً", "ٍ", "ٌ", "ٰ", "ـ"
DIACRITICS = {FATHA, KASRA, DAMMA, SUKUN, SHADDA, FATHATAN, KASRATAN, DAMMATAN, SUPERSCRIPT_ALEF}

# Arabic-keyboard variants → Urdu letters
NORMALIZE = {"ي": "ی", "ى": "ی", "ك": "ک", "ه": "ہ", "ة": "ۃ", "ۀ": "ۂ", "أ": "ا", "إ": "ا", "ٱ": "ا", TATWEEL: ""}
PUNCT = {"۔": "।", "،": ",", "؟": "?", "؛": ";", "٪": "%", "«": '"', "»": '"'}
DIGITS = {**{chr(0x06F0 + i): str(i) for i in range(10)}, **{chr(0x0660 + i): str(i) for i in range(10)}}

URDU_LETTERS = set(CONSONANTS) | {"ا", "آ", "و", "ی", "ے", "ۓ", "ئ", "ؤ", "ء", "ع", "ں", "ھ", "ۂ"}
_WORD_RE = re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]+")

# ----------------------------------------------------------------------------------------- lexicon
# High-frequency words whose pronunciation the rules can't recover (unwritten short vowels, diphthongs,
# irregular spellings). Spoken forms are used where they differ from formal Hindi spelling (یہ→ये, وہ→वो).
_LEXICON_SRC = """
میں:मैं ہم:हम تم:तुम آپ:आप وہ:वो یہ:ये اس:इस اُس:उस ان:इन اُن:उन انہیں:उन्हें انہوں:उन्हों اسے:उसे انہی:उन्हीं
ہمیں:हमें تمہیں:तुम्हें مجھے:मुझे مجھ:मुझ تجھے:तुझे تجھ:तुझ میرا:मेरा میری:मेरी میرے:मेरे تیرا:तेरा تیری:तेरी
تیرے:तेरे ہمارا:हमारा ہماری:हमारी ہمارے:हमारे تمہارا:तुम्हारा تمہاری:तुम्हारी تمہارے:तुम्हारे اپنا:अपना اپنی:अपनी
اپنے:अपने کوئی:कोई کچھ:कुछ سب:सब کون:कौन کیا:क्या کیوں:क्यों کیسے:कैसे کیسا:कैसा کیسی:कैसी کہاں:कहाँ کب:कब
کتنا:कितना کتنی:कितनी کتنے:कितने جو:जो جب:जब تب:तब جہاں:जहाँ وہاں:वहाँ یہاں:यहाँ ایسا:ऐसा ایسی:ऐसी ایسے:ऐसे
ویسا:वैसा ویسے:वैसे جیسا:जैसा جیسے:जैसे جیسی:जैसी اتنا:इतना اتنی:इतनी اتنے:इतने
کا:का کی:की کے:के کو:को سے:से پر:पर تک:तक نے:ने اور:और یا:या لیکن:लेकिन مگر:मगर کہ:कि تو:तो بھی:भी ہی:ही
نہ:न نہیں:नहीं مت:मत اگر:अगर کیونکہ:क्योंकि پھر:फिर اب:अब ابھی:अभी آج:आज کل:कल پرسوں:परसों ساتھ:साथ
بعد:बाद پہلے:पहले اندر:अंदर باہر:बाहर اوپر:ऊपर نیچے:नीचे پاس:पास دور:दूर بہت:बहुत زیادہ:ज़्यादा کم:कम
تھوڑا:थोड़ा تھوڑی:थोड़ी تھوڑے:थोड़े بالکل:बिल्कुल صرف:सिर्फ़ شاید:शायद ضرور:ज़रूर واقعی:वाक़ई ہمیشہ:हमेशा
کبھی:कभी ہر:हर خود:ख़ुद بغیر:बग़ैर یعنی:यानी وغیرہ:वग़ैरह لیے:लिए لئے:लिए کیلئے:के_लिए کیلیے:के_लिए
ذرا:ज़रा جلدی:जल्दी آہستہ:आहिस्ता سارا:सारा ساری:सारी سارے:सारे آگے:आगे پیچھے:पीछे اچانک:अचानक
ہے:है ہیں:हैं ہوں:हूँ ہو:हो تھا:था تھی:थी تھے:थे تھیں:थीं ہوا:हुआ ہوئی:हुई ہوئے:हुए ہوگا:होगा ہوگی:होगी
ہوگے:होगे ہونا:होना ہوتا:होता ہوتی:होती ہوتے:होते گا:गा گی:गी گے:गे رہا:रहा رہی:रही رہے:रहे رہتا:रहता
رہتی:रहती رہتے:रहते کر:कर کرنا:करना کرتا:करता کرتی:करती کرتے:करते کرو:करो کریں:करें کرے:करे کرکے:करके
دیا:दिया دی:दी دیں:दें دو:दो دے:दे دینا:देना دیتا:देता دیتی:देती دیتے:देते لیا:लिया لی:ली لو:लो لے:ले
لینا:लेना گیا:गया گئی:गई گئے:गए جا:जा جانا:जाना جاتا:जाता جاتی:जाती جاتے:जाते جاؤ:जाओ جائے:जाए جائیں:जाएँ
آیا:आया آئی:आई آئے:आए آنا:आना آتا:आता آتی:आती آتے:आते آؤ:आओ آئیں:आएँ سکتا:सकता سکتی:सकती سکتے:सकते
چاہیے:चाहिए چاہئے:चाहिए چاہتا:चाहता چاہتی:चाहती چاہتے:चाहते کہا:कहा کہو:कहो کہنا:कहना کہتا:कहता
کہتی:कहती کہتے:कहते بولا:बोला بول:बोल بولو:बोलो دیکھ:देख دیکھا:देखा دیکھو:देखो دیکھیں:देखें سن:सुन سنو:सुनो
سنا:सुना سنیں:सुनें رکھ:रख رکھو:रखो رکھا:रखा مل:मिल ملا:मिला ملی:मिली ملے:मिले ملنا:मिलना ملتے:मिलते
چل:चल چلو:चलो چلا:चला چلی:चली چلے:चले بیٹھ:बैठ بیٹھو:बैठो سمجھ:समझ سمجھا:समझा سمجھو:समझो سوچ:सोच
لگتا:लगता لگتی:लगती لگتے:लगते لگا:लगा لگی:लगी پتا:पता پتہ:पता معلوم:मालूम شروع:शुरू ختم:ख़त्म بتا:बता
بتاؤ:बताओ بتایا:बताया بنا:बना بنایا:बनाया پڑھ:पढ़ پڑھا:पढ़ा لکھ:लिख لکھا:लिखा کھا:खा پی:पी سو:सो
السلام:अस्सलाम علیکم:अलैकुम وعلیکم:वालैकुम شکریہ:शुक्रिया خدا:ख़ुदा حافظ:हाफ़िज़ اللہ:अल्लाह انشاءاللہ:इंशाअल्लाह
ماشاءاللہ:माशाअल्लाह جی:जी ہاں:हाँ ٹھیک:ठीक اچھا:अच्छा اچھی:अच्छी اچھے:अच्छे برا:बुरा بری:बुरी برے:बुरे
بڑا:बड़ा بڑی:बड़ी بڑے:बड़े چھوٹا:छोटा چھوٹی:छोटी چھوٹے:छोटे نیا:नया نئی:नई نئے:नए پرانا:पुराना پرانی:पुरानी
خوش:ख़ुश خوشی:ख़ुशी دوست:दोस्त دوستو:दोस्तो دوستوں:दोस्तों بھائی:भाई بہن:बहन امی:अम्मी ابو:अब्बू ماں:माँ
باپ:बाप بیٹا:बेटा بیٹی:बेटी بچہ:बच्चा بچے:बच्चे بچوں:बच्चों لوگ:लोग لوگوں:लोगों آدمی:आदमी عورت:औरत نام:नाम
کام:काम گھر:घर دن:दिन رات:रात صبح:सुबह شام:शाम وقت:वक़्त سال:साल مہینہ:महीना مہینے:महीने ہفتہ:हफ़्ता
ہفتے:हफ़्ते آواز:आवाज़ بات:बात باتیں:बातें زبان:ज़बान اردو:उर्दू انگریزی:अंग्रेज़ी ہندی:हिंदी پاکستان:पाकिस्तान
شہر:शहर ملک:मुल्क دنیا:दुनिया زندگی:ज़िंदगी دل:दिल پیار:प्यार محبت:मोहब्बत پانی:पानी کھانا:खाना چائے:चाय
موسم:मौसम سکول:स्कूल اسکول:स्कूल کتاب:किताब سبق:सबक़ استاد:उस्ताद طالب:तालिब علم:इल्म مدد:मदद سوال:सवाल
جواب:जवाब مسئلہ:मसला ضرورت:ज़रूरत خیال:ख़याल طرح:तरह طرف:तरफ़ حال:हाल جان:जान یار:यार پیسے:पैसे پیسہ:पैसा
ایک:एक تین:तीन چار:चार پانچ:पाँच چھ:छह سات:सात آٹھ:आठ نو:नौ دس:दस ہزار:हज़ार لاکھ:लाख پہلا:पहला
پہلی:पहली دوسرا:दूसरा دوسری:दूसरी تیسرا:तीसरा منٹ:मिनट گھنٹہ:घंटा گھنٹے:घंटे آسان:आसान مشکل:मुश्किल
ضروری:ज़रूरी خوبصورت:ख़ूबसूरत مزہ:मज़ा مزے:मज़े سچ:सच جھوٹ:झूठ سفر:सफ़र خبر:ख़बर خبریں:ख़बरें حکومت:हुकूमत
اسلام:इस्लाम مسلمان:मुसलमान نماز:नमाज़ رمضان:रमज़ान عید:ईद مبارک:मुबारक سالگرہ:सालगिरह ملاقات:मुलाक़ात
امید:उम्मीद یقین:यक़ीन فون:फ़ोन انٹرنیٹ:इंटरनेट ویڈیو:वीडियो چینل:चैनल مصنوعی:मसनूई ذہانت:ज़हानत
تعلیم:तालीम اسکرین:स्क्रीन کمپیوٹر:कंप्यूटर بٹن:बटन آپکا:आपका آپکی:आपकी آپکے:आपके
وجہ:वजह توجہ:तवज्जो براہ:बराहे کرم:करम مہربانی:मेहरबानी تیاری:तैयारी تیار:तैयार فوراً:फ़ौरन
دیر:देर تیز:तेज़ کھیل:खेल بولنا:बोलना بولتا:बोलता بولتی:बोलती بولتے:बोलते خاموش:ख़ामोश دوبارہ:दोबारा
بہتر:बेहतर بہترین:बेहतरीन معاف:माफ़ ممکن:मुमकिन شکل:शक्ल عقل:अक़्ल قدر:क़द्र فکر:फ़िक्र شکر:शुक्र
صبر:सब्र ذکر:ज़िक्र عمر:उम्र علاوہ:अलावा مطلب:मतलब ملازمت:मुलाज़मत کاروبار:कारोबार بازار:बाज़ार
ڈاکٹر:डॉक्टर پارک:पार्क ویب:वेब سائٹ:साइट پروڈکٹ:प्रोडक्ट شیئر:शेयर لائک:लाइक کمپنی:कंपनी
سبسکرائب:सब्सक्राइब کمنٹ:कमेंट پوسٹ:पोस्ट موبائل:मोबाइल ایپ:ऐप یوٹیوب:यूट्यूब انجینئر:इंजीनियर
ٹیچر:टीचर کلاس:क्लास ٹیسٹ:टेस्ट پروگرام:प्रोग्राम آفس:ऑफ़िस میٹنگ:मीटिंग پلان:प्लान ٹائم:टाइम
"""
# Verb stems (and a few noun bases) used for suffix-stripping: لکھیں → لکھ + یں → लिख + ें.
_STEMS_SRC = """
سکھا:सिखा سیکھ:सीख پوچھ:पूछ بیچ:बेच خرید:ख़रीद بھیج:भेज اٹھ:उठ جاگ:जाग ڈھونڈ:ढूँढ رو:रो ہنس:हँस کھول:खोल بند:बंद لا:ला بھول:भूल یاد:याद چاہ:चाह روک:रोक پہنچ:पहुँच نکل:निकल بدل:बदल لگ:लग سنبھال:संभाल مان:मान پہچان:पहचान چھوڑ:छोड़ توڑ:तोड़ جوڑ:जोड़ گن:गिन پکڑ:पकड़ بھاگ:भाग اتر:उतर چڑھ:चढ़ کھینچ:खींच پھینک:फेंक سمجھا:समझा بتا:बता بنا:बना ڈال:डाल گر:गिर اڑ:उड़ ہٹ:हट بچ:बच سجا:सजा جیت:जीत ہار:हार تھک:थक سوچ:सोच ٹوٹ:टूट چمک:चमक رک:रुक دیکھ:देख سن:सुन کر:कर مل:मिल چل:चल بول:बोल رکھ:रख لکھ:लिख پڑھ:पढ़ کھا:खा پی:पी جا:जा آ:आ دے:दे لے:ले رہ:रह دوست:दोस्त
"""
LEXICON: dict[str, str] = {}
for _pair in _LEXICON_SRC.split():
    _ur, _hi = _pair.split(":", 1)
    LEXICON[_ur] = _hi.replace("_", " ")


# ----------------------------------------------------------------------------------------- rules
def normalize_urdu(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    return "".join(NORMALIZE.get(c, c) for c in text)


def _strip_diacritics(word: str) -> str:
    return "".join(c for c in word if c not in DIACRITICS)


def _transliterate_word(word: str) -> str:
    """Rule-based conversion of one Urdu word (letters + optional diacritics).

    ``state`` tracks what the output currently ends in: "start" (nothing yet), "cons" (a consonant carrying
    its inherent vowel) or "vowel". A short vowel typed as a diacritic after a consonant is held in ``short``
    and either lengthened by a following vowel letter (ِ + ی → ी, ُ + و → ू, َ + ی → ै, َ + و → ौ) or written
    as a matra before the next consonant.
    """
    letters: list[str] = []
    marks: list[str] = []  # diacritics attached after each letter
    for ch in word:
        if ch in DIACRITICS:
            if letters:
                marks[-1] += ch
        else:
            letters.append(ch)
            marks.append("")

    out: list[str] = []
    state = "start"
    short: str | None = None
    n = len(letters)

    def short_of(m: str) -> str | None:
        return "i" if KASRA in m else "u" if DAMMA in m else "a" if FATHA in m else None

    def flush() -> None:
        nonlocal short
        if short in ("i", "u") and state == "cons":
            out.append(MATRA[short])
        short = None

    def emit_vowel(v: str) -> None:
        nonlocal state, short
        short = None
        out.append(MATRA[v] if state == "cons" else INDEPENDENT[v])
        state = "vowel"

    def emit_consonant(dev: str) -> None:
        nonlocal state
        flush()
        out.append(dev)
        state = "cons"

    i = 0
    while i < n:
        c, m = letters[i], marks[i]
        nxt = letters[i + 1] if i + 1 < n else ""
        final = i == n - 1

        if c in ("ا", "ع") and state == "start":  # word-initial vowel carrier
            sv = short_of(m)
            if nxt == "ا":  # عادت → आदत
                out.append(INDEPENDENT["aa"])
                i += 2
            elif nxt == "ی" and sv != "a" and short_of(marks[i + 1]) is None:
                out.append(INDEPENDENT["ii" if sv == "i" else "e"])
                i += 2
            elif nxt == "ی" and sv == "a":
                out.append(INDEPENDENT["ai"])
                i += 2
            elif nxt == "و" and short_of(marks[i + 1]) is None:
                out.append(INDEPENDENT["uu" if sv == "u" else "au" if sv == "a" else "o"])
                i += 2
            else:
                out.append(INDEPENDENT[sv if sv in ("i", "u") else "a"])
                i += 1
                state = "vowel"
                continue
            state = "vowel"
            continue

        if c == "آ":
            emit_vowel("aa")
        elif c == "ا":
            if FATHATAN in m:  # فوراً → फ़ौरन
                out.append("न")
            else:
                emit_vowel("aa") if state == "cons" else out.append(INDEPENDENT["aa"])
                state = "vowel"
        elif c == "ع":  # medial/final ain after a consonant ≈ long "aa"; otherwise silent
            if state == "cons" and nxt not in ("ا", "و", "ی", "ے"):
                emit_vowel("aa")
        elif c == "و":
            if state != "cons" or nxt in ("ا", "ی", "ے") or (short is None and SHADDA in m):
                emit_consonant("व")
            elif short == "a":
                emit_vowel("au")
            elif short == "u":
                emit_vowel("uu")
            elif final or nxt == "ں":
                emit_vowel("o")
            else:
                emit_vowel("uu")
        elif c == "ی":
            if state != "cons":
                emit_consonant("य")
            elif short == "a":
                emit_vowel("ai")
            elif short == "i":
                emit_vowel("ii")
            elif nxt in ("ا", "و") or (nxt == "ہ" and i + 1 == n - 1):
                flush()
                out.append(MATRA["i"] + "य")
                state = "cons"
            elif nxt == "ں" and i + 1 == n - 1:
                emit_vowel("e")  # plural / subjunctive ending -یں → -ें
            else:
                emit_vowel("ii")
        elif c in ("ے", "ۓ"):
            emit_vowel("ai" if short == "a" else "e")
        elif c == "ۂ":
            emit_vowel("e")
        elif c == "ئ":  # hamza seat: starts a new vowel
            flush()
            state = "vowel"
            if nxt == "ے":
                out.append(INDEPENDENT["e"]); i += 1
            elif nxt == "ی":
                out.append(INDEPENDENT["ii"]); i += 1
            elif nxt in ("و", "ؤ"):
                out.append(INDEPENDENT["o"]); i += 1
            elif nxt == "ا":
                out.append(INDEPENDENT["aa"]); i += 1
            else:
                out.append(INDEPENDENT["i"])
        elif c == "ؤ":
            flush()
            out.append(INDEPENDENT["o"])
            state = "vowel"
        elif c == "ء":
            pass
        elif c == "ں":
            flush()
            out.append(ANUSVARA)
        elif c == "ھ":
            emit_consonant((VIRAMA + "ह") if state == "cons" else "ह")
        elif c == "ہ" and final and state == "cons" and short is None:
            emit_vowel("aa")  # final he after a consonant is a vowel: کمرہ → कमरा
        elif c in CONSONANTS:
            if nxt == "ھ":
                dev = ASPIRATED.get(c, CONSONANTS[c] + VIRAMA + "ह")
                i += 1
                m = marks[i]
            else:
                dev = CONSONANTS[c]
            emit_consonant(dev)
            if SHADDA in m:
                out.extend([VIRAMA, dev])
            if SUKUN in m:
                out.append(VIRAMA)
            short = short_of(m)
            if SUPERSCRIPT_ALEF in m:
                emit_vowel("aa")
        else:
            flush()
            out.append(c)
        i += 1
    flush()
    return "".join(out)


STEMS: dict[str, str] = dict(p.split(":", 1) for p in _STEMS_SRC.split())

# Inflectional suffixes, longest first, with their Devanagari endings.
_SUFFIXES = [
    ("ئیں", "एँ"), ("یئے", "िए"), ("تیں", "तीं"), ("وں", "ों"), ("یں", "ें"), ("نا", "ना"), ("نے", "ने"), ("نی", "नी"),
    ("تا", "ता"), ("تی", "ती"), ("تے", "ते"), ("ئے", "ए"), ("ئی", "ई"), ("یا", "या"), ("یے", "िए"), ("ے", "े"),
    ("ی", "ी"), ("ا", "ा"), ("و", "ो"),
]
_VOWEL_SIGNS = "ािीुूेैोौ"
_AFTER_VOWEL = {"ें": "एँ", "ों": "ओं", "े": "ए", "ी": "ई", "ा": "आ", "ो": "ओ", "िए": "इए"}


def _attach(stem_dev: str, suffix_dev: str) -> str:
    """Join a suffix to a stem: matras after a consonant, independent vowels after a vowel-final stem."""
    if stem_dev and stem_dev[-1] in _VOWEL_SIGNS + "आ" and suffix_dev in _AFTER_VOWEL:
        return stem_dev + _AFTER_VOWEL[suffix_dev]
    return stem_dev + suffix_dev


def _from_stem(bare: str) -> str | None:
    for suf, dev in _SUFFIXES:
        if bare.endswith(suf) and len(bare) > len(suf):
            stem = bare[: -len(suf)]
            base = STEMS.get(stem) or LEXICON.get(stem)
            if base:
                return _attach(base, dev)
    return None


def transliterate_word(word: str, sentence_initial: bool = False) -> str:
    bare = _strip_diacritics(word)
    if word == bare:  # no diacritics typed → lexicon, then stem + suffix, then letter rules
        if bare == "میں":
            return "मैं" if sentence_initial else "में"
        if bare in LEXICON:
            return LEXICON[bare]
        if bare in STEMS:
            return STEMS[bare]
        via_stem = _from_stem(bare)
        if via_stem:
            return via_stem
    return _transliterate_word(word)


def has_urdu(text: str) -> bool:
    return any(c in URDU_LETTERS for c in text)


_FUTURE = {"گا": "गा", "گی": "गी", "گے": "गे"}
_PUNCT_SPLIT = re.compile(r"[۔،؟؛٪!?;:\"()«»]|(?<!\d)[.,]|[.,](?!\d)")
_PUNCT_ONLY = re.compile(r"[۔،؟؛٪!?;:\"()«».,]+")
# After these words (or a comma/sentence start) میں is usually the pronoun "I" (मैं), otherwise "in" (में).
_MAIN_AFTER = {"کہ", "اور", "تو", "جب", "اگر", "پھر", "لیکن", "مگر", "کیونکہ", "جی", "ہاں", "اب"}


def urdu_to_devanagari(text: str) -> str:
    """Convert Urdu-script text to Devanagari for the XTTS Hindi model. Non-Urdu text passes through."""
    text = normalize_urdu(text)
    text = "".join(DIGITS.get(c, c) for c in text)
    # Separate punctuation from words so it can drive context. Urdu punctuation lives in the Arabic Unicode
    # block, so the word regex alone would glue it to words. Decimal points/commas inside numbers stay put.
    text = _PUNCT_SPLIT.sub(lambda m: f" {m.group(0)} ", text)
    tokens = re.split(r"(\s+)", text)
    out: list[str] = []
    sentence_start = True  # start of sentence: میں → मैं
    clause_start = True  # after a comma or conjunction: میں → मैं
    prev_word = ""
    for tok in tokens:
        if not tok:
            continue
        if tok.isspace():
            out.append(" ")
            continue
        if _PUNCT_ONLY.fullmatch(tok):
            mapped = "".join(PUNCT.get(c, c) for c in tok)
            while out and out[-1] == " ":
                out.pop()  # no space before punctuation
            out.append(mapped)
            if re.search(r"[।.!?\n]", mapped):
                sentence_start = True
            if re.search(r"[,;:]", mapped):
                clause_start = True
            prev_word = ""
            continue
        if not _WORD_RE.search(tok):  # Latin words, numbers: pass through untouched
            out.append(tok)
            prev_word = ""
            sentence_start = clause_start = False
            continue
        bare = _strip_diacritics(tok)
        if bare in _FUTURE and prev_word:
            # future tense is written apart in Urdu but joined in Devanagari: چلیں گے → चलेंगे
            while out and out[-1] == " ":
                out.pop()
            out.append(_FUTURE[bare])
        else:
            initial = sentence_start or clause_start or prev_word in _MAIN_AFTER
            out.append(transliterate_word(tok, sentence_initial=initial))
        prev_word = bare
        sentence_start = clause_start = False
    return re.sub(r"\s+", " ", "".join(out)).strip()
