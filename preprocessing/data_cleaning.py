import re

INVALID_TEXTS = [
    '-', '--', '---', 'tidak ada', 'tdk ada', 'ga ada', 'gak ada',
    'nggak ada', 'kosong', 'nihil', 'nothing', 'none', 'no comment',
    'ya', 'y', 'ok', 'okay', 'okey', 'baik', 'bagus', 'cukup',
    '', ' '
]

def is_invalid(text: str) -> bool:
    if text is None:
        return True
    t = str(text).strip().lower()
    return t in INVALID_TEXTS or len(t) == 0

def clean_text(text: str) -> str:
    if text is None:
        return ""
    text = str(text).lower()

    # Hapus karakter non-ASCII (emoji, simbol aneh)
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)

    # Hapus URL (http/https)
    text = re.sub(r'http\S+|www\S+', ' ', text)

    # Hapus tanda baca dan simbol
    text = re.sub(r'[!$%^&*@#()_+|~=`{}\[\]%\-:";\'<>?,.\/]', ' ', text)

    # Hapus angka
    text = re.sub(r'\d+', ' ', text)

    # Koreksi duplikasi huruf lebih dari 2x → "baguuuusss" jadi "bagus"
    text = re.sub(r'([a-z])\1{2,}', r'\1', text)

    # Hapus spasi ganda
    text = re.sub(r'\s+', ' ', text)

    return text.strip()
