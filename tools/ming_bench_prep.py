#!/usr/bin/env python3
"""为 Ming-3.0-tts-0.5B 端侧基准（MingBench）预先算好音色和 token id。

端侧还没有 Qwen2 BPE 分词器和参考音频特征提取（路线第 6、7 步），基准只测 AR + flow + 声码器，
所以把这两样在电脑上算好，打进 debug 包的 assets/ming_bench/。

用法：
  pip install onnxruntime tokenizers<0.23 soundfile soxr kaldi-native-fbank numpy
  python3 tools/ming_bench_prep.py --model <ming-3.0-tts-0.5b-onnx 目录> --ref lingguang.wav \
      --ref-text "诶，你今天有空吗？我们能不能聊聊这件事啊？" --out app/src/debug/assets/ming_bench

模型：KuroiSenko/ming-3.0-tts-0.5b-onnx @761bd0dc（MIT，上游 inclusionAI/Ming-3.0-tts-0.5B，MIT）。
参考音频：上游仓库 data/voice_presets/voice_audio/lingguang.wav（MIT）。
提示词布局照上游 prompt_contract.build_input_ids（dense，1 个说话人，无 instruction）。

输出（小端）：
  voice.bin   "MINGV001" | int32 nf | f32[896] 说话人槽 | f32[nf*64] 参考 latent
  <name>.ids  "MINGI001" | int32 n | int32 spkPos | int32 latPos | int32 ids[n] | int32 len | utf8 文本
"""
import argparse, os, struct
import numpy as np, onnxruntime as ort, soundfile as sf, soxr, kaldi_native_fbank as knf
from tokenizers import Tokenizer

TEXTS = [
    ("zh_short", "Chinese", "傍晚的风从山口吹过来，远处的云慢慢染成了金色。"),
    ("zh_long", "Chinese", "今天下午我们在会议室把新版本过了一遍，大家都觉得声音自然了很多，下周可以先发给一小部分用户试用。"),
    ("en_short", "English", "The evening wind drifts down from the hills, and the far clouds slowly turn to gold."),
]

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--ref", required=True)
ap.add_argument("--ref-text", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=1895)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rng = np.random.default_rng(a.seed)
S = lambda n: ort.InferenceSession(os.path.join(a.model, n), providers=["CPUExecutionProvider"])

wav, sr = sf.read(a.ref, dtype="float32", always_2d=True); wav = wav.mean(1)
o = knf.FbankOptions(); o.frame_opts.dither = 0; o.frame_opts.samp_freq = 16000; o.mel_opts.num_bins = 80
fb = knf.OnlineFbank(o); fb.accept_waveform(16000, soxr.resample(wav, sr, 16000).tolist()); fb.input_finished()
feat = np.stack([fb.get_frame(i) for i in range(fb.num_frames_ready)]).astype(np.float32)
feat -= feat.mean(0, keepdims=True)
spk = S("speaker_embedding.onnx").run(None, {"input": feat[None]})[0].reshape(1, 192)
spk_e = S("speaker_projection.onnx").run(None, {"spk_emb": spk.astype(np.float32)})[0].reshape(896)
w44 = soxr.resample(wav, sr, 44100).astype(np.float32)
w44 = np.concatenate([np.zeros((-len(w44)) % 3528, np.float32), w44])
nf = len(w44) // 3528
lat = S("audio_encoder.onnx").run(None, {"waveform": w44[None], "posterior_noise": rng.standard_normal((1, nf, 64)).astype(np.float32)})[0]
with open(os.path.join(a.out, "voice.bin"), "wb") as f:
    f.write(b"MINGV001"); f.write(struct.pack("<i", nf))
    f.write(spk_e.astype("<f4").tobytes()); f.write(lat.reshape(-1).astype("<f4").tobytes())

tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
enc = lambda s: tok.encode(s, add_special_tokens=False).ids
assert enc("<audio>") == [151706] and enc("<audioPatch>") == [151705]
for name, lang, text in TEXTS:
    ids = (enc("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n") + enc("<|im_start|>user\n")
           + enc(f"Please generate speech based on the following description.\nTarget language: {lang}.\n")
           + enc("  speaker_1:") + enc("<|vision_start|>") + enc("<|vision_pad|>") + enc("<|vision_end|>\n")
           + enc(" Text input:\n") + enc(a.ref_text) + enc(text)
           + enc("<|im_end|>\n") + enc("<|im_start|>assistant\n") + enc("<audio>"))
    spk_pos = ids.index(151652) + 1
    lat_pos = len(ids); ids += [151705] * nf
    tb = text.encode("utf-8")
    with open(os.path.join(a.out, name + ".ids"), "wb") as f:
        f.write(b"MINGI001"); f.write(struct.pack("<iii", len(ids), spk_pos, lat_pos))
        f.write(np.array(ids, "<i4").tobytes()); f.write(struct.pack("<i", len(tb))); f.write(tb)
    print(name, len(ids), spk_pos, lat_pos)
print("voice nf", nf)
