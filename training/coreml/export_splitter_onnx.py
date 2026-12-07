# ONNX export of the BMY 3-stem splitter core for Groove Lab (2026-12-07). Same interface as the htdemucs pieces Groove Lab
# already runs: inputs mix [1,2,343980] and mag [1,4,2048,336] (demucs-web prepareModelInput), outputs freq [1,S,4,2048,336]
# and time [1,S,2,343980]; sources drums, perc, other.
import sys, torch, numpy as np
sys.path.insert(0, '/tmp/cml'); sys.argv_saved = list(sys.argv)
src = open('/tmp/cml/export.py').read().split('import coremltools')[0]          # builds `core`, `tr`, `mix`, `mag`, `m`
exec(src)
OUT = sys.argv_saved[3]
torch.onnx.export(core, (mix, mag), OUT, input_names=['mix', 'mag'], output_names=['freq', 'time'], opset_version=17, dynamo=False)
import onnxruntime as ort
s = ort.InferenceSession(OUT, providers=['CPUExecutionProvider'])
f, t = s.run(None, {'mix': mix.numpy(), 'mag': mag.numpy()})
with torch.no_grad(): x, xt = core(mix, mag)
print('onnx vs torch max diff freq %.2e time %.2e' % (np.abs(f - x.numpy()).max(), np.abs(t - xt.numpy()).max()), f.shape, t.shape)
