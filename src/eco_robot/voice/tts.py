"""語音合成：Windows 內建 SAPI 語音（預設「Microsoft Hanhan」，臺灣華語，Microsoft）。

Speaker.say 逐句朗讀，朗讀中按 Enter 可以打斷；to_wav 把文字存成 16 kHz 單聲道 wav（產生測試語音用）。
可用的語音：python -m eco_robot.voice.tts --list"""
import sys

ASYNC, PURGE = 1, 2  # SpeechVoiceSpeakFlags
SAFT16kHz16BitMono = 18


def _voice(name):
    import comtypes.client
    v = comtypes.client.CreateObject("SAPI.SpVoice")
    tokens = v.GetVoices()
    for i in range(tokens.Count):
        if name.lower() in tokens.Item(i).GetDescription().lower():
            v.Voice = tokens.Item(i)
            return v
    names = [tokens.Item(i).GetDescription() for i in range(tokens.Count)]
    print("找不到語音「%s」，改用預設語音。可用：%s" % (name, "、".join(names)), file=sys.stderr)
    return v


def _enter_pressed():
    if sys.platform != "win32" or not sys.stdin.isatty():
        return False
    import msvcrt
    hit = False
    while msvcrt.kbhit():
        hit = msvcrt.getwch() in "\r\n" or hit
    return hit


class Speaker:
    def __init__(self, voice="Hanhan", rate=0):
        self.v = _voice(voice)
        self.v.Rate = rate

    def say(self, text):
        """逐句朗讀；使用者按 Enter 就停，回傳 False。"""
        print("機器人：" + text, flush=True)
        self.v.Speak(text, ASYNC)
        while not self.v.WaitUntilDone(50):
            if _enter_pressed():
                self.stop(); return False
        return True

    def stop(self):
        self.v.Speak("", ASYNC | PURGE)


def to_wav(text, path, voice="Hanhan", rate=0):
    import comtypes.client
    v = _voice(voice); v.Rate = rate
    st = comtypes.client.CreateObject("SAPI.SpFileStream")
    fmt = comtypes.client.CreateObject("SAPI.SpAudioFormat"); fmt.Type = SAFT16kHz16BitMono
    st.Format = fmt
    st.Open(str(path), 3)  # SSFMCreateForWrite
    v.AudioOutputStream = st
    v.Speak(text)
    st.Close()


if __name__ == "__main__":
    if "--list" in sys.argv:
        import comtypes.client
        ts = comtypes.client.CreateObject("SAPI.SpVoice").GetVoices()
        print("\n".join(ts.Item(i).GetDescription() for i in range(ts.Count)))
    else:
        Speaker().say(" ".join(sys.argv[1:]) or "你好，我是環保小幫手。")
