# Core ML export of the BMY 3-stem splitter for an on-device speed test (2026-12-07). The network core only: the STFT /
# inverse STFT stay outside (vDSP in Swift), as in other on-device Demucs ports. Inputs: mix [1,2,L] waveform and its
# spectrogram as real/imag channels [1,4,F,T]; outputs: spectral estimate [1,S,4,F,T] and time-branch estimate [1,S,2,L].
import sys, torch, numpy as np
sys.path.insert(0, '/home/claude/repo/training'); import bmy_stems as bs
from einops import rearrange
P = sys.argv[1]; OUT = sys.argv[2]
c = torch.load(P, map_location='cpu', weights_only=False)
m = bs.build_model(list(c['sources'])); m.load_state_dict(c['state']); m.eval()
L = int(m.segment * m.samplerate)
class Core(torch.nn.Module):
    def __init__(s, h): super().__init__(); s.h = h
    def forward(s, mix, mag):
        h = s.h; x = mag; B, C, Fq, T = x.shape
        mean = x.mean(dim=(1, 2, 3), keepdim=True); std = x.std(dim=(1, 2, 3), keepdim=True); x = (x - mean) / (1e-5 + std)
        xt = mix; meant = xt.mean(dim=(1, 2), keepdim=True); stdt = xt.std(dim=(1, 2), keepdim=True); xt = (xt - meant) / (1e-5 + stdt)
        saved, saved_t, lengths, lengths_t = [], [], [], []
        for idx, encode in enumerate(h.encoder):
            lengths.append(x.shape[-1]); inject = None
            if idx < len(h.tencoder):
                lengths_t.append(xt.shape[-1]); tenc = h.tencoder[idx]; xt = tenc(xt)
                if not tenc.empty: saved_t.append(xt)
                else: inject = xt
            x = encode(x, inject)
            if idx == 0 and h.freq_emb is not None:
                frs = torch.arange(x.shape[-2]); emb = h.freq_emb(frs).t()[None, :, :, None].expand_as(x); x = x + h.freq_emb_scale * emb
            saved.append(x)
        if h.crosstransformer:
            if h.bottom_channels:
                b, cc, f, t = x.shape; x = rearrange(x, "b c f t-> b c (f t)"); x = h.channel_upsampler(x); x = rearrange(x, "b c (f t)-> b c f t", f=f); xt = h.channel_upsampler_t(xt)
            x, xt = h.crosstransformer(x, xt)
            if h.bottom_channels:
                x = rearrange(x, "b c f t-> b c (f t)"); x = h.channel_downsampler(x); x = rearrange(x, "b c (f t)-> b c f t", f=f); xt = h.channel_downsampler_t(xt)
        for idx, decode in enumerate(h.decoder):
            skip = saved.pop(-1); x, pre = decode(x, skip, lengths.pop(-1))
            offset = h.depth - len(h.tdecoder)
            if idx >= offset:
                tdec = h.tdecoder[idx - offset]; length_t = lengths_t.pop(-1)
                if tdec.empty: pre = pre[:, :, 0]; xt, _ = tdec(pre, None, length_t)
                else: skip = saved_t.pop(-1); xt, _ = tdec(xt, skip, length_t)
        S = len(h.sources); x = x.view(B, S, -1, Fq, T) * std[:, None] + mean[:, None]
        xt = xt.view(B, S, -1, mix.shape[-1]) * stdt[:, None] + meant[:, None]
        return x, xt
torch.backends.mha.set_fastpath_enabled(False)   # plain attention ops, convertible
core = Core(m).eval()
mix = torch.randn(1, 2, L) * 0.1
with torch.no_grad():
    z = m._spec(mix); mag = m._magnitude(z)
    # check: the core + the model's own mask / iSTFT reproduce the full model
    x, xt = core(mix, mag); full = m(mix)
    zout = m._mask(z, x); y = m._ispec(zout, L) + xt
    print('L', L, 'mag', tuple(mag.shape), 'max diff vs full model %.2e' % float((y - full).abs().max()), flush=True)
    tr = torch.jit.trace(core, (mix, mag))
import coremltools as ct
ml = ct.convert(tr, inputs=[ct.TensorType(name='mix', shape=mix.shape), ct.TensorType(name='spec', shape=mag.shape)],
                outputs=[ct.TensorType(name='spec_out'), ct.TensorType(name='wave_out')],
                minimum_deployment_target=ct.target.iOS17, compute_precision=ct.precision.FLOAT16, convert_to='mlprogram')
ml.short_description = 'BMY 3-stem splitter core (drums / perc / other), research prototype - speed test only'
ml.save(OUT); print('saved', OUT)
