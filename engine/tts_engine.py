# -*- coding: utf-8 -*-
"""
TTS 语音合成引擎（对应文档 4.6）
双引擎设计，保证任何环境下都有语音：
  主引擎  Edge-TTS：微软神经网络语音 zh-CN-XiaoxiaoNeural，语速 -20%，输出 MP3（需联网）
  降级引擎 Windows SAPI：本地语音 Microsoft Huihui（女声），语速放慢，输出 WAV（离线可用）
主引擎失败（网络不可达/超时）时自动降级到本地引擎。

用法：python tts_engine.py <文本> <输出文件> [--engine edge|sapi]
  默认 engine=edge；edge 失败自动降级 sapi（输出路径后缀自动换成 .wav）

输出 JSON（stdout）：
  {"code": 0, "audio": "实际输出路径", "engine": "edge|sapi", "format": "mp3|wav"}
  {"code": -1, "error": "..."}
"""
import sys
import os
import json
import asyncio

VOICE = "zh-CN-XiaoxiaoNeural"
RATE = "-20%"
EDGE_TIMEOUT = 20  # 秒：网络不可达时快速失败，触发降级

SAPI_CHINESE_HINTS = ("Chinese", "中文", "Huihui", "Yaoyao", "Kangkeng", "Tracy", "Danny")


def synth_edge(text, out_path):
    """主引擎：Edge-TTS 神经网络语音（MP3）"""
    import edge_tts

    async def _run():
        await asyncio.wait_for(
            edge_tts.Communicate(text, VOICE, rate=RATE).save(out_path),
            timeout=EDGE_TIMEOUT,
        )

    asyncio.run(_run())
    if not os.path.exists(out_path) or os.path.getsize(out_path) < 1000:
        raise RuntimeError("edge-tts 生成的音频为空")


def synth_sapi(text, out_path):
    """降级引擎：Windows SAPI 本地语音（WAV，离线可用）"""
    import win32com.client

    voice = win32com.client.Dispatch("SAPI.SpVoice")
    voices = voice.GetVoices()
    picked = None
    for i in range(voices.Count):
        desc = voices.Item(i).GetDescription()
        if any(h in desc for h in SAPI_CHINESE_HINTS):
            picked = i
            break
    if picked is not None:
        voice.Voice = voices.Item(picked)
    voice.Rate = -2  # 放慢语速（适老化）

    fs = win32com.client.Dispatch("SAPI.SpFileStream")
    fs.Open(out_path, 3, False)  # 3 = SSFMCreateForWrite
    voice.AudioOutputStream = fs
    voice.Speak(text)
    fs.Close()

    if not os.path.exists(out_path) or os.path.getsize(out_path) < 1000:
        raise RuntimeError("SAPI 未生成音频（系统可能缺少语音包）")


def main():
    args = sys.argv[1:]
    if len(args) < 2:
        print(json.dumps({"code": -1, "error": "usage: tts_engine.py <text> <out> [--engine edge|sapi]"}), flush=True)
        sys.exit(1)
    text, out_path = args[0], args[1]
    engine = "edge"
    if "--engine" in args:
        i = args.index("--engine")
        if i + 1 < len(args):
            engine = args[i + 1]

    # 主引擎：Edge-TTS
    if engine == "edge":
        try:
            synth_edge(text, out_path)
            print(json.dumps({"code": 0, "audio": out_path, "engine": "edge", "format": "mp3"},
                             ensure_ascii=False), flush=True)
            return
        except Exception as e:  # noqa: BLE001
            edge_err = str(e)
        # 自动降级：换 .wav 后缀走本地 SAPI
        try:
            root, _ = os.path.splitext(out_path)
            wav_path = root + ".wav"
            synth_sapi(text, wav_path)
            print(json.dumps({"code": 0, "audio": wav_path, "engine": "sapi", "format": "wav",
                              "fallback_from": "edge: " + edge_err[:120]},
                             ensure_ascii=False), flush=True)
            return
        except Exception as e2:  # noqa: BLE001
            print(json.dumps({"code": -1, "error": "edge: %s | sapi: %s" % (edge_err, e2)},
                             ensure_ascii=False), flush=True)
            sys.exit(1)

    # 直接指定本地 SAPI 引擎
    try:
        synth_sapi(text, out_path)
        print(json.dumps({"code": 0, "audio": out_path, "engine": "sapi", "format": "wav"},
                         ensure_ascii=False), flush=True)
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"code": -1, "error": str(e)}, ensure_ascii=False), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
