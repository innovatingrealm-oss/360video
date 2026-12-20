# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import json

root = Path(__file__).resolve().parent
cells = []


def add(source, kind='code'):
    if kind == 'code':
        compile(source, 'notebook', 'exec')
    cells.append(dict(cell_type=kind, id=f'cell-{len(cells)}', metadata={},
                      source=source.splitlines(keepends=True),
                      **(dict(outputs=[], execution_count=None) if kind == 'code' else {})))


add("""# Test panoramic decoding on a free hosted GPU
Use a **free** hosted Colab GPU runtime or Kaggle GPU notebook with internet enabled.
Check the account quota first. This notebook cannot inspect billing. Do not connect
a local runtime. No Drive mount, secrets, training, video uploads or model publishing.
The test downloads only the public [Wan VAE](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers)
and software. Project code uses [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0).
These are mathematical test signals, not a dataset or generated scenes.
Download results.json before disconnecting. Delete the runtime afterwards.""", 'markdown')
add('''import os, sys, subprocess, json, time, gc, math
from pathlib import Path
colab = Path('/content').is_dir() and any(k.startswith('COLAB_') for k in os.environ)
kaggle = Path('/kaggle/working').is_dir() and 'KAGGLE_KERNEL_RUN_TYPE' in os.environ
if not (colab or kaggle):
    raise RuntimeError('Hosted notebook required. Local execution disabled.')
import torch
if not torch.cuda.is_available():
    raise RuntimeError('No hosted GPU available. Stop and retry with free quota.')
gpu = torch.cuda.get_device_name(0)
if '5090' in gpu or 'GeForce' in gpu:
    raise RuntimeError('Consumer GPU blocked for this experiment.')
print(gpu, torch.__version__, torch.cuda.mem_get_info())
subprocess.check_call([sys.executable,'-m','pip','install','-q','diffusers==0.36.0','safetensors'])''')
add((root/'stripe.py').read_text())
add('''from diffusers import AutoencoderKLWan
revision = '0fad780a534b6463e45facd96134c9f345acfa5b'
vae = AutoencoderKLWan.from_pretrained(
    "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", revision=revision, subfolder="vae",
    torch_dtype=torch.float32, use_safetensors=True).eval().to('cuda')
vae.use_tiling = False
W, H, T, N, PAD = 64, 32, 3, 4, 6
S = vae.spatial_compression_ratio
assert S == 8 and vae.config.z_dim == 16

def signal(phase):
    c, t, y, x = torch.meshgrid(*(torch.arange(i, dtype=torch.float32)
                                 for i in (16,T,H,W)), indexing='ij')
    a = 2*math.pi*(x - phase - t*2)/W
    raw = 0.5*torch.sin((1+c%3)*a + y/7) + (torch.cos(a)>0.90).float() - 0.2
    def col(v):
        return torch.tensor(v).reshape(16,1,1,1)
    return (raw*col(vae.config.latents_std) + col(vae.config.latents_mean))[None]

def offset_for(z):
    delta = (z-z.roll(1,-1)).abs().mean(dim=(0,1,3)).amax(dim=0)
    return choose_offset(delta.tolist(), N, PAD)

@torch.inference_mode()
def run(z, mode):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    off = offset_for(z) if mode == 'adaptive' else 0
    count = 1 if mode in ('full', 'reference') else N
    pad = 0 if mode in ('full', 'no_context') else PAD
    out = None
    for src,dst in strips(W,count,off,pad):
        block = vae.decode(z[...,src].contiguous().cuda()).sample.cpu()
        assert block.shape[-1] == S*len(src)
        if out is None:
            out = block.new_empty((*block.shape[:-1],W*S))
        cols = (torch.tensor(dst)[:,None]*S + torch.arange(S)).flatten()
        out.index_copy_(-1,cols,block[...,pad*S:(pad+len(dst))*S])
        del block
    torch.cuda.synchronize()
    stats = dict(mode=mode, offset=off, seconds=time.perf_counter()-start,
                 peak_MiB=torch.cuda.max_memory_allocated()/2**20)
    if not torch.isfinite(out).all():
        raise ValueError('Non-finite output')
    return out, stats''')
add("""The padded full-width decode is a **proxy**, not ground truth. Compare adaptive
against fixed with identical context. Compare peak allocation and time against full.
Measure all columns because moving a join can hide a defect at the original seam.
CPU output assembly trades VRAM for host RAM and transfers. This times only decoding.""", 'markdown')
add('''results = dict(gpu=gpu,torch=torch.__version__,revision=revision,rows=[])
run(signal(0),'fixed')  # warmup
for phase in (0,5,10,15):
    z = signal(phase)
    reference, ref_stats = run(z,'reference')
    for mode in ('full','no_context','fixed','adaptive'):
        out, row = run(z,mode)
        error = out-reference
        gradient_error = (error-error.roll(1,-1)).abs().mean((0,1,2,3))
        row.update(phase=phase, mae=error.abs().mean().item(),
                   wrap_gradient_error=gradient_error[0].item(),
                   worst_column_gradient_error=gradient_error.max().item(),
                   temporal_error=error.diff(dim=2).abs().mean().item())
        results['rows'].append(row)
        Path('results.json').write_text(json.dumps(results,indent=2,allow_nan=False))
        print(row)
        del out, error
    del reference
del vae
gc.collect()
torch.cuda.empty_cache()''')
(root/'360-cloud.ipynb').write_text(json.dumps(
    dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(
        name='python3',display_name='Python 3',language='python')), cells=cells), indent=1)+'\n')
