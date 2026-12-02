"""語音辨識：OpenAI Whisper large-v3（MLX）。"""
import os, re
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
MODEL, REV = "mlx-community/whisper-large-v3-mlx", "49e6aa286ad60c14352c404340ded53710378a11"
# 短句範例比主題清單有效；清單型長提示會引發重複幻聽
PROMPT = "請去撿寶特瓶。把瓶子撿起來放進回收桶。停下來。"
_path = None


def transcribe(audio):
    """audio：16 kHz 單聲道 float32。沒有聲音或疑似幻聽時回傳空字串。"""
    global _path
    if len(audio) < 16000 * 0.25 or np.sqrt(np.mean(audio ** 2)) < 0.003:
        return ""
    import mlx_whisper
    from huggingface_hub import snapshot_download
    _path = _path or snapshot_download(MODEL, revision=REV)
    audio = np.pad(audio, (4000, 12000 if len(audio) < 16000 else 8000))  # 前後補靜音比較穩
    r = mlx_whisper.transcribe(audio.astype(np.float32), path_or_hf_repo=_path, language="zh", initial_prompt=PROMPT,
                               condition_on_previous_text=False, temperature=0.0, no_speech_threshold=0.6)
    t = "".join(s["text"] for s in r["segments"] if not (s["no_speech_prob"] > 0.6 and s["avg_logprob"] < -0.8)).strip()
    if any(s["compression_ratio"] > 2.4 for s in r["segments"]):
        return ""  # 重複幻聽
    if t and (t in PROMPT and len(t) > 12 or re.search(r"字幕|訂閱|按讚|感謝觀看|謝謝觀看|Amara", t) or (len(t) > 12 and len(set(t)) <= 4)):
        return ""  # Whisper 在靜音時常見的幻聽
    return t
