"""Split the BMY splitter ONNX graph into N pieces that run one after another (2026-12-08), like the htdemucs split model
Groove Lab already runs: each piece is a small ONNX model; tensors crossing a cut are passed between pieces by name.
Packs everything into one file for Groove Lab: 8-byte little-endian header length, JSON manifest, then the pieces."""
import onnx, sys, json, struct, numpy as np
from onnx import helper, shape_inference
SRC, OUT, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
m = onnx.load(SRC)
m = shape_inference.infer_shapes(m)
g = m.graph
inits = {t.name: t for t in g.initializer}
vi = {v.name: v for v in list(g.value_info) + list(g.input) + list(g.output)}
nodes = list(g.node)
producer = {o: i for i, n in enumerate(nodes) for o in n.output}
def nbytes(n): return sum(int(np.prod(inits[x].dims)) * 4 for x in n.input if x in inits)
total = sum(nbytes(n) for n in nodes); cuts = [0]; acc = 0
for i, n in enumerate(nodes):
    acc += nbytes(n)
    if acc >= total * len(cuts) / N and len(cuts) < N and i + 1 < len(nodes): cuts.append(i + 1)
cuts.append(len(nodes))
piece_of = {}
for p in range(len(cuts) - 1):
    for i in range(cuts[p], cuts[p + 1]): piece_of[i] = p
graph_out = {o.name for o in g.output}
# tensors each piece needs from outside (not initializers, not constants we can copy)
pieces = []
for p in range(len(cuts) - 1):
    idx = list(range(cuts[p], cuts[p + 1])); own = {o for i in idx for o in nodes[i].output}
    extra_nodes, ins, used_inits = [], [], set()
    def need(x):
        if not x or x in own: return
        if x in inits: used_inits.add(x); return
        j = producer.get(x)
        if j is not None and nodes[j].op_type == 'Constant':
            if all(c.name != nodes[j].name for c in extra_nodes): extra_nodes.append(nodes[j])
            return
        if x not in ins: ins.append(x)
    for i in idx:
        for x in nodes[i].input: need(x)
        for a in nodes[i].attribute:                       # subgraphs (If / Loop) are not expected here
            assert a.type != onnx.AttributeProto.GRAPH, nodes[i].op_type
    pieces.append(dict(idx=idx, extra=extra_nodes, ins=ins, inits=used_inits, own=own))
# outputs: anything produced here that a later piece (or the graph) needs
for p, P in enumerate(pieces):
    later = set(x for Q in pieces[p + 1:] for x in Q['ins']) | graph_out
    P['outs'] = [o for i in P['idx'] for o in nodes[i].output if o in later]
def tvi(name):
    if name in vi: return vi[name]
    raise KeyError('no shape for ' + name)
man = dict(format='bmy-split-1', model='bmy_splitter_v4c', inputs=['mix', 'mag'], outputs={'freq': 'freq', 'time': 'time'}, pieces=[])
blobs = []
for p, P in enumerate(pieces):
    sub = helper.make_graph(P['extra'] + [nodes[i] for i in P['idx']], f'piece{p}', [tvi(x) for x in P['ins']], [tvi(x) for x in P['outs']],
                            [inits[x] for x in sorted(P['inits'])])
    sm = helper.make_model(sub, opset_imports=m.opset_import, ir_version=m.ir_version)
    b = sm.SerializeToString(); blobs.append(b)
    man['pieces'].append(dict(file=f'piece_{p:02d}.onnx', size=len(b), inputs=P['ins'], outputs=P['outs']))
    print(p, f'{len(b) / 1e6:6.1f} MB', 'in', len(P['ins']), 'out', len(P['outs']), flush=True)
hdr = json.dumps(man).encode()
with open(OUT, 'wb') as f:
    f.write(struct.pack('<Q', len(hdr))); f.write(hdr)
    for b in blobs: f.write(b)
print('packed', OUT, sum(map(len, blobs)) / 1e6, 'MB')
