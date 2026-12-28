# MicMask TTS 基准测试包说明（给 @LWWZH，issue #40）

这个包用来在天玑 9400+ 上一次测完 GPT-SoVITS（现有 TTS）和 Ming-3.0-tts-0.5B（零样本克隆），口径和你在 #40 贴的 Qwen3-TTS 那组对齐：
每条语料 1 次 warmup（丢弃）+ 3 次测量取中位数，固定 seed，ONNX Runtime 1.29 CPU EP，intra-op 线程默认 4，ALL_OPT。
语料用的就是你 ModelTest 里的 zh-short（23 字）、zh-long（159 字）、en-short，方便直接对比。

## 1. 安装
- 安装 `MicMask-TTS-bench-*.apk`。包名是 `com.taocrypt.micmask.bench`，桌面名「MicMask 基准」，和官方 MicMask 可以同时装，互不影响。
- 首次打开按引导走完即可，不需要开无障碍、Shizuku 或麦克风权限，只用「文字转语音」页。

## 2. 下载模型（都在 App 里点，约 2.2 GB，建议连 Wi-Fi）
进入「文字转语音」页：
1. GPT-SoVITS：页面上方提示下载 TTS 模型，点下载（约 615 MB）。
2. 「合成引擎」切到「Ming（实验）」，在下方「Ming 离线模型（实验）」卡片点下载（约 1.04 GB）。会先对 5 个镜像测速再选最快的。
3. 出现「Ming 音色」卡片后，点「下载建音色模型」（约 520 MB：audio_encoder 494 MB、speaker_projection、CAM++ 声纹模型）。
4. 合成引擎可以切回 GPT-SoVITS，不影响基准。

模型来源：GPT-SoVITS 用 MicMask 现有的模型仓库；Ming 用 KuroiSenko/ming-3.0-tts-0.5b-onnx（revision 761bd0dc，MIT）。

## 3. 跑基准
1. 建议：充电器拔掉、关掉省电模式、电量 50% 以上、其他 App 都关掉，和 Qwen3 那组条件一致。
2. 「文字转语音」页最上面有「基准模式」卡片，线程数默认 4（要做线程扫描可以改成 2/6/8 各跑一次）。
3. 点「开始基准」。依次跑：
   - GPT-SoVITS：zh-short、zh-long（GSV 只支持中文）
   - Ming：先用内置参考音频（上游 lingguang.wav，约 3.3 秒）在端侧建音色，单独记编码耗时和峰值；再用这个音色跑 zh-short、zh-long、en-short。TTS 页「用 NPU 加速 flow」开关决定这一行跑 CPU 还是本机 NPU：关着是 CPU（ming），开着且可用时走 NPU（骁龙 ming_npu，需先在 AI 变声页下载 NPU 组件；天玑 ming_mtk_npu，需 Android 12 及以上），开着但不可用记跳过原因、不回退 CPU 跑。NPU 第一次跑时要在手机上准备模型（天玑写出并编译约几分钟、另占约 400 MB，之后从编译缓存加载；骁龙首次准备约半分钟），这段时间记在该行的加载耗时里。如果校验没通过、实际回退了 CPU、或测的这几遍里有单帧回退过 CPU，NPU 行会记「NPU 未生效」错误、不记性能数字（避免把 CPU 或混合数字误记成纯 NPU）
4. 全程大约 20–40 分钟，屏幕会保持常亮，请不要切后台或锁屏。卡片上会显示当前进度，跑完显示摘要。

## 4. 发回什么
点「打包分享结果」，会生成一个 zip（`micmask-tts-bench-<机型>-<时间>.zip`），用系统分享发出来（贴到 issue 或网盘都行）。里面有：
- `bench.json`：机型 / SoC / SDK / ORT 与 LiteRT 版本、线程数；每个后端的冷加载耗时、峰值 VmHWM；每条语料的中位数（总合成时间、RTF、首个可播块、音频时长、帧数、ms/帧、各阶段耗时）以及 4 次（含 warmup）的原始数据；每次测量前后的 thermal status / thermal headroom / 电量 / 电池温度；Ming 建音色的耗时、峰值和与 Python 结果的说话人向量相似度
- 每条语料一条 WAV（3 次里耗时居中那次）
- `logs.zip`：App 日志和 logcat

## 5. 指标口径
- 总合成时间：从开始合成到整段音频出来，不含模型加载（加载单独记在 load_ms，是冷启动那次）。
- 首个可播块：第一段文本合成完、可以开始播放的时间。两个后端都是按句切段、逐段整段生成（不是流式），所以短句的首块 ≈ 总时间，长文的首块是第一句的时间。
- 各阶段：GSV 为 G2P / BERT / encoder / prefill / AR / vits；Ming 为 tokenize / embed / prefill / AR（含 flow、aggregator、decode）/ flow / aggregator / decode / vocoder。
- ms/帧：AR 总耗时 ÷ 帧数。GSV 一帧约 20 ms 音频（50 Hz 语义 token），Ming 一帧 80 ms 音频。
- 峰值 VmHWM：每个后端开始前清零一次（写 /proc/self/clear_refs），所以是各后端自己的峰值；bench.json 里 peak_reset=false 表示清不掉，那时是累计值。

## 6. 已知情况
- 这个包只在我们这边编译通过、单测通过，还没在任何真机上跑过基准流程；如果中途报错，直接把「打包分享结果」的 zip 发回来就行，日志在里面。
- Ming 首次加载要十几秒；token_embedding 每段会临时打开一次（为了压峰值），所以 embed 阶段会有每段 1–2 秒的固定开销，这是已知的优化点。
- Ming 只用了一个内置参考音频，没有测你自己的参考音；需要的话可以在「Ming 音色」里「新建音色」，但不在基准流程里。
