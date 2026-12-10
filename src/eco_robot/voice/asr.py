"""語音辨識：OpenAI Whisper large-v3，用 faster-whisper（CTranslate2）在 Windows 執行。
權重：Systran/faster-whisper-large-v3（SYSTRAN 將 OpenAI 原始權重轉成 CTranslate2 格式，未重新訓練）。
有 NVIDIA 顯示卡用 cuda（int8_float16），否則用 cpu（int8）；可用環境變數 ECO_ASR_DEVICE 指定。"""
import glob
import os
import re
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np

MODEL, REV = "Systran/faster-whisper-large-v3", "edaa852ec7e145841d8ffdb056a99866b5f0a478"
# 短句範例比主題清單有效；清單型長提示會引發重複幻聽
PROMPT = "請去撿寶特瓶。把瓶子撿起來放進回收桶。停下來。"
_model = None


def _cuda_dlls():
    """CTranslate2 需要 cuBLAS 12 與 cuDNN 9 的 DLL：從 CUDA Toolkit、PyTorch 與 nvidia-* 套件的資料夾找。"""
    if sys.platform != "win32":
        return
    dirs = [os.path.join(os.environ.get("CUDA_PATH", ""), "bin")]
    try:
        import torch
        dirs.append(os.path.join(os.path.dirname(torch.__file__), "lib"))
    except ImportError:
        pass
    dirs += glob.glob(os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", "*", "bin"))
    for d in dirs:
        if os.path.isdir(d):
            os.add_dll_directory(d)
            os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]


def load():
    """載入模型（約 3 GB）。語音對話開始前先呼叫，讓辨識先占用顯示記憶體，剩下的再給作答模型。"""
    global _model
    if _model is None:
        _cuda_dlls()
        import ctranslate2
        from faster_whisper import WhisperModel
        from huggingface_hub import snapshot_download
        dev = os.environ.get("ECO_ASR_DEVICE") or ("cuda" if ctranslate2.get_cuda_device_count() else "cpu")
        _model = WhisperModel(snapshot_download(MODEL, revision=REV), device=dev, compute_type="int8_float16" if dev == "cuda" else "int8")
    return _model


def transcribe(audio):
    """audio：16 kHz 單聲道 float32。沒有聲音或疑似幻聽時回傳空字串。"""
    if len(audio) < 16000 * 0.25 or np.sqrt(np.mean(audio ** 2)) < 0.003:
        return ""
    audio = np.pad(audio, (4000, 12000 if len(audio) < 16000 else 8000))  # 前後補靜音比較穩
    # beam_size=1：和原本 MLX 版一樣用貪婪解碼
    segs, _ = load().transcribe(audio.astype(np.float32), language="zh", initial_prompt=PROMPT, beam_size=1,
                                condition_on_previous_text=False, temperature=0.0, no_speech_threshold=0.6, vad_filter=False)
    segs = list(segs)
    t = "".join(s.text for s in segs if not (s.no_speech_prob > 0.6 and s.avg_logprob < -0.8)).strip()
    if any(s.compression_ratio > 2.4 for s in segs):
        return ""  # 重複幻聽
    if t and (t in PROMPT and len(t) > 12 or re.search(r"字幕|訂閱|按讚|感謝觀看|謝謝觀看|Amara", t) or (len(t) > 12 and len(set(t)) <= 4)):
        return ""  # Whisper 在靜音時常見的幻聽
    return t
