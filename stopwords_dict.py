from nltk.corpus import stopwords

stopwords_dict = {
    "amh": [],  # Amharic
    "ara": stopwords.words("arabic"),
    "ben": stopwords.words("bengali"),
    "deu": stopwords.words("german"),
    "eng": stopwords.words("english"),
    "spa": stopwords.words("spanish"),
    "fas": [],  # Persian
    "hau": [],  # Hausa
    "hin": [],  # Hindi
    "ita": stopwords.words("italian"),
    "mya": [],  # Myanmar
    "nep": stopwords.words("nepali"),  # Nepali
    "rus": stopwords.words("russian"),
    "tel": [],  # Telugu
    "tur": stopwords.words("turkish"),
    "urd": [],  # Urdu
    "zho": stopwords.words("chinese"),
    "khm": [],  # Khmer
    "ori": [],  # Odia
    "pol": [], # Polish
    "pan": [],  # Punjabi
    "swa": [],  # Swahili
}