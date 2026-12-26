#!/usr/bin/env python3
"""把 Ming ONNX 里的 MatMulNBits（4/8 位分块量化）还原成普通 MatMul + fp32/fp16 权重，供 NPU（QNN HTP）用。
用法：python3 tools/ming_dequant.py in.onnx out.onnx [--fp16]
数值与原图一致（量化误差保留，只是换成 HTP 支持的算子）。flow_head 把 10 步 Euler 展开成 502 个节点，
但它们共用约 50 份权重：同一份量化权重只还原一次。"""
import sys, numpy as np, onnx
from onnx import numpy_helper, helper

src, dst = sys.argv[1], sys.argv[2]; fp16 = "--fp16" in sys.argv
m = onnx.load(src)
g = m.graph
inits = {i.name: i for i in g.initializer}
def arr(n): return numpy_helper.to_array(inits[n])

def dequant(n):
    at = {a.name: helper.get_attribute_value(a) for a in n.attribute}
    K, N, bits, bs = at["K"], at["N"], at.get("bits", 4), at["block_size"]
    q = arr(n.input[1]); sc = arr(n.input[2]).astype(np.float32).reshape(N, -1)
    nb = sc.shape[1]
    if bits == 4:
        vals = np.stack([q & 0x0F, q >> 4], -1).reshape(N, nb, -1)[:, :, :bs].astype(np.float32)
    elif bits == 8:
        vals = q.reshape(N, nb, -1)[:, :, :bs].astype(np.float32)
    else:
        raise SystemExit(f"bits={bits}")
    if len(n.input) > 3 and n.input[3]:
        zp = arr(n.input[3])
        if bits == 4 and zp.dtype == np.uint8:
            zp = np.stack([zp & 0x0F, zp >> 4], -1).reshape(N, -1)[:, :nb].astype(np.float32)
        else:
            zp = zp.astype(np.float32).reshape(N, nb)
    else:
        zp = np.full((N, nb), 2 ** (bits - 1), np.float32)
    if len(n.input) > 4 and n.input[4]:
        raise SystemExit("g_idx 不支持")
    w = ((vals - zp[:, :, None]) * sc[:, :, None]).reshape(N, nb * bs)[:, :K]
    return np.ascontiguousarray(w.T).astype(np.float16 if fp16 else np.float32)   # [K, N]

new_nodes, drop, done, added = [], set(), {}, []
for n in g.node:
    if n.op_type != "MatMulNBits":
        new_nodes.append(n); continue
    key = tuple(n.input[1:4])
    if key not in done:
        wn = n.input[1] + "_deq"
        added.append(numpy_helper.from_array(dequant(n), wn))
        if fp16:
            new_nodes.append(helper.make_node("Cast", [wn], [wn + "_f32"], to=onnx.TensorProto.FLOAT)); wn += "_f32"
        done[key] = wn
    wn = done[key]
    drop.update(x for x in n.input[1:5] if x)
    out = n.output[0]; bias = n.input[5] if len(n.input) > 5 and n.input[5] else None
    if bias:
        new_nodes.append(helper.make_node("MatMul", [n.input[0], wn], [out + "_nobias"], name=n.name + "_mm"))
        new_nodes.append(helper.make_node("Add", [out + "_nobias", bias], [out], name=n.name + "_b"))
    else:
        new_nodes.append(helper.make_node("MatMul", [n.input[0], wn], [out], name=n.name + "_mm"))
del g.node[:]; g.node.extend(new_nodes)
keep = [i for i in g.initializer if i.name not in drop] + added
del g.initializer[:]; g.initializer.extend(keep)
if not any(x.domain == "com.microsoft" for x in g.node):
    for o in list(m.opset_import):
        if o.domain == "com.microsoft": m.opset_import.remove(o)
print("unique weights", len(done), "nodes", len(g.node))
onnx.save(m, dst)
print("ok", dst)
