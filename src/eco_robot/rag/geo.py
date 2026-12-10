"""語音地名容錯：把字轉成拼音比對 22 縣市發音。只猜不改：一律回問使用者。
拼音轉換用作業系統內建的 ICU「Han-Latin; Latin-ASCII」：Windows 10 以上的 icu.dll；macOS 用 CoreFoundation（同一套 ICU 規則）。"""
import ctypes
import ctypes.util
import functools
import json
import re
import sys

from eco_robot.paths import ROOT as PROJECT_ROOT

if sys.platform == "win32":
    _icu = ctypes.WinDLL("icu.dll")
    _icu.utrans_openU.restype = ctypes.c_void_p
    _icu.utrans_openU.argtypes = [ctypes.c_wchar_p, ctypes.c_int32, ctypes.c_int, ctypes.c_wchar_p, ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    _icu.utrans_transUChars.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_int32,
                                        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int)]
    _err = ctypes.c_int(0)
    _tr = _icu.utrans_openU("Han-Latin; Latin-ASCII", -1, 0, None, 0, None, ctypes.byref(_err))
    assert _err.value <= 0 and _tr, "ICU 轉拼音失敗：%d" % _err.value

    @functools.lru_cache(4096)
    def pinyin(t):
        buf = ctypes.create_unicode_buffer(t, 400)
        n, lim, e = ctypes.c_int32(len(t)), ctypes.c_int32(len(t)), ctypes.c_int(0)
        _icu.utrans_transUChars(_tr, buf, ctypes.byref(n), 400, 0, ctypes.byref(lim), ctypes.byref(e))
        return buf.value[:n.value]
else:
    _cf = ctypes.CDLL(ctypes.util.find_library("CoreFoundation"))
    _cf.CFStringCreateWithCString.restype = _cf.CFStringCreateMutableCopy.restype = ctypes.c_void_p
    _cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
    _cf.CFStringCreateMutableCopy.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_void_p]
    _cf.CFStringTransform.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool]
    _cf.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
    _cf.CFRelease.argtypes = [ctypes.c_void_p]

    @functools.lru_cache(4096)
    def pinyin(t):
        a = _cf.CFStringCreateWithCString(None, t.encode(), 0x08000100); m = _cf.CFStringCreateMutableCopy(None, 0, a)
        for k in ("kCFStringTransformMandarinLatin", "kCFStringTransformStripDiacritics"):
            _cf.CFStringTransform(m, None, ctypes.c_void_p.in_dll(_cf, k), False)
        b = ctypes.create_string_buffer(400); _cf.CFStringGetCString(m, b, 400, 0x08000100)
        _cf.CFRelease(m); _cf.CFRelease(a)
        return b.value.decode()


def fuzz(s):  # 臺灣口音常混淆：ㄓㄔㄕ/ㄗㄘㄙ、ㄣ/ㄥ、ㄋ/ㄌ、ㄈ/ㄏ
    s = re.sub("^([zcs])h", r"\1", s)
    s = re.sub("ng$", "n", s)
    s = re.sub("^n", "l", s)
    return re.sub("^hu(?=[aeo])", "f", s) if s.startswith("hu") and s not in ("hua",) else s


def _ed(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]


_common = None


def _is_word(w):
    """語料裡常見的詞（家裡、花瓶、金屬…）不是聽錯的地名。"""
    global _common
    if _common is None:
        p = PROJECT_ROOT / "data/processed/corpus.jsonl"
        _common = "\n".join(json.loads(l)["text"] for l in p.read_text(encoding="utf-8").splitlines())
    return _common.count(w) >= 2


def guess(q, counties):
    """句首像縣市名但字不對時，回傳 (候選縣市清單, 去掉地名後的問題)。"""
    m = re.match(r"^(我在|我住在?|在)?([一-鿿]{2})([一-鿿])?", q)
    if not m or _is_word(m[2]):
        return [], q
    w, third = m[2], m[3] or ""
    suf = {"shi": "市", "xian": "縣"}.get(pinyin(third), "") if third else ""
    if not (third == "的" or suf):
        return [], q
    a = pinyin(w).split()
    best = []
    for c in counties:
        if suf and c[2] != suf and c[:2] in ("新竹", "嘉義"):
            continue
        b = pinyin(c[:2]).split()
        fa, fb = [fuzz(x) for x in a], [fuzz(x) for x in b]
        d = sum(_ed(x, y) for x, y in zip(fa, fb))
        if d <= 1 and any(x == y for x, y in zip(fa, fb)):
            best.append((d, c))
    if not best:
        return [], q
    lo = min(d for d, _ in best)
    rest = re.sub(r"^的", "", q[m.end(2) + (1 if suf else 0):])
    return [c for d, c in best if d == lo], rest
