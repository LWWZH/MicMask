#!/usr/bin/env python3
"""生成 Qwen2 分词对拍数据：core/src/test/resources/ming_tok_fixture.json（文本 → Python tokenizers 的 id）。
用法：pip install "tokenizers<0.23"; python3 tools/ming_tok_fixture.py <ming 模型目录>"""
import json, os, random, sys
from tokenizers import Tokenizer

tok = Tokenizer.from_file(os.path.join(sys.argv[1], "tokenizer.json"))
cases = [
    "", " ", "  ", "\n", "\n\n", " \n ", "\t", "a", "A", "你", "你好", "你好，世界！", "Hello, world!",
    "傍晚的风从山口吹过来，远处的云慢慢染成了金色。",
    "The evening wind drifts down from the hills, and the far clouds slowly turn to gold.",
    "我今年25岁，身高1.75米，体重62.5公斤。", "2026年12月27日 02:45", "百分之三十七点五", "37.5%", "3,141,592",
    "I'm here, you're there, they've gone, we'll see, he'd go, it's ok, don't.", "IT'S DON'T I'M",
    "iPhone 15 Pro Max 发布了", "GPT-SoVITS v2ProPlus 和 Ming-3.0-tts", "e-mail: test@example.com",
    "https://hf-mirror.com/KuroiSenko/ming", "C:\\Users\\a\\b.txt", "a  b   c    d", "end with spaces   ", "   leading",
    "line1\nline2\r\nline3\n\n\npara", "全角，标点；符号：“引号”‘单引’（括号）【方括号】《书名》……——",
    "😀🎉👍🏽 emoji 表情", "ｆｕｌｌｗｉｄｔｈ ＡＢＣ １２３", "é vs e\u0301 composed", "ﬁ ligature", "Ⅻ ① ²",
    "日本語のテキストです。", "한국어 텍스트", "Русский текст", "العربية", "ไทย", "\u00a0nbsp\u3000ideographic space",
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n", "<audio><audioPatch><audioPatch>", "x<tts>y",
    "<|vision_start|><|vision_pad|><|vision_end|>\n", "<|im_end|<|im_end|>", "< |im_start| >",
    "诶，你今天有空吗？我们能不能聊聊这件事啊？", "啊啊啊啊啊啊啊啊啊啊", "aaaaaaaaaaaaaaaaaaaa", "1234567890123",
    "!!!???...", "'s's's", "x's", "  'll", "\u200b零宽\u200d连接",
]
rnd = random.Random(1895)
pool = "的一是了我不人在他有这个上们来到时大地为子中你说生国年着就那和要她出也得里后自以会家可下而过天去能对小多然于心学么之都好看起发当没成只如事把还用第样道想作种开美总从无情己面最女但现前些所同日手又行意动方期它头经长儿回位分爱老因很给名法间斯知世什两次使身者被高已亲其进此话常与活正感abcdefgXYZ0123456789 ，。！？、；：,.!?'\"()-\n%$&"
for _ in range(300):
    cases.append("".join(rnd.choice(pool) for _ in range(rnd.randint(1, 40))))
out = [{"text": s, "ids": tok.encode(s, add_special_tokens=False).ids} for s in cases]
dst = os.path.join(os.path.dirname(__file__), "../core/src/test/resources/ming_tok_fixture.json")
json.dump(out, open(dst, "w"), ensure_ascii=False)
print(len(out), "cases ->", os.path.normpath(dst))
