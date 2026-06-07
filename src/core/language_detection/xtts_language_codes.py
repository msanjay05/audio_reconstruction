"""XTTS v2 language code constants shared across extraction and synthesis."""

WHISPER_TO_XTTS_LANGUAGE_CODE = {
    "en": "en",
    "es": "es",
    "fr": "fr",
    "de": "de",
    "it": "it",
    "pt": "pt",
    "pl": "pl",
    "tr": "tr",
    "ru": "ru",
    "nl": "nl",
    "cs": "cs",
    "ar": "ar",
    "zh": "zh-cn",
    "hu": "hu",
    "ko": "ko",
    "ja": "ja",
    "hi": "hi",
}

SUPPORTED_XTTS_LANGUAGE_CODES = frozenset(WHISPER_TO_XTTS_LANGUAGE_CODE.values())
