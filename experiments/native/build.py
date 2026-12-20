# SPDX-License-Identifier: Apache-2.0
"""Build a private cloud benchmark without copying upstream model code."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
cells = []


def add(source, kind='code'):
    if kind == 'code':
        compile(source, 'cloud', 'exec')
    cells.append(dict(cell_type=kind, id=f'cell-{len(cells)}', metadata={},
                      source=source.splitlines(keepends=True),
                      **(dict(outputs=[], execution_count=None) if kind == 'code' else {})))


add("""# Native text-to-360° baseline · private experiment
Original notebook code under Apache 2.0. External [PanoWan](https://github.com/VariantConst/PanoWan)
and [Wan](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) are downloaded into a fresh hosted
session. No upload, local fallback, training or Drive mount. Run only on a free hosted
GPU with internet, enough host RAM and roughly 18 GB of downloads. The notebook cannot
verify billing. Standard free runtimes may be too small. CUDA is separately licensed.
This is an optional benchmark, not an approved distributable stack.
Keep the raw result private, including any unintended people. Save the private files
before deleting the session. No face-free or realism certification is automated.""", 'markdown')
add('''import os, sys, json, shutil, subprocess, time, struct, hashlib, tempfile, tarfile, urllib.request
from pathlib import Path
if not ((Path('/content').is_dir() and any(k.startswith('COLAB_') for k in os.environ))
        or (Path('/kaggle/working').is_dir() and 'KAGGLE_KERNEL_RUN_TYPE' in os.environ)):
    raise RuntimeError('Hosted runtime required. Local execution disabled.')
import torch, psutil
if not torch.cuda.is_available() or 'GeForce' in torch.cuda.get_device_name() or '5090' in torch.cuda.get_device_name():
    raise RuntimeError('Use an available hosted datacenter GPU only.')
if torch.cuda.get_device_capability()[0] < 8:
    raise RuntimeError('This reference path uses native BF16. T4 and P100 sessions are unsupported.')
if psutil.virtual_memory().available < 22*2**30 or shutil.disk_usage('.').free < 22*2**30:
    raise RuntimeError('Conservative preflight requires 22 GiB available host RAM and disk each.')
print(torch.cuda.get_device_name(), torch.__version__, torch.cuda.mem_get_info())
subprocess.check_call([sys.executable,'-m','pip','install','-q','transformers==4.57.3',
    'huggingface-hub==0.36.0','modelscope==1.33.0','ftfy==6.3.1','imageio-ffmpeg',
    'imageio','sentencepiece','einops','safetensors','accelerate','pandas','click'])
''')
add('models = '+(root/'models.json').read_text()+'''
from huggingface_hub import hf_hub_download
rev = "b76c0e358001a1c337d365a3d0cdfcd6bf0c2de5"
base = Path(tempfile.mkdtemp(dir=Path.cwd()))
archive = base/'code.tar.gz'
def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()
urllib.request.urlretrieve('https://codeload.github.com/VariantConst/PanoWan/tar.gz/'+rev, archive)
if digest(archive) != 'fbe0b35363e3822f1d1721f75f7382973d6b8dd832eff5e251954a9b73cd5ab4':
    raise RuntimeError('Code archive changed. Recheck the revision before proceeding.')
with tarfile.open(archive) as package:
    package.extractall(base, filter='data')
src = base/('PanoWan-'+rev)/'src'
sys.path.insert(0,str(src))
os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN']='1'
for repo,meta in models.items():
    for name,info in meta['files'].items():
        p = Path(hf_hub_download(repo, name, revision=meta['revision'],
                                 local_dir=base/repo,token=False))
        if p.stat().st_size != info['size'] or digest(p) != info['sha256']:
            raise RuntimeError('Model file mismatch: '+name)
''')
add('''import numpy as np
import imageio_ffmpeg as ff
from PIL import Image
import diffsynth
if not Path(diffsynth.__file__).resolve().is_relative_to(src):
    raise RuntimeError('Unexpected model code. Start a clean session.')
from diffsynth.models.model_manager import ModelManager
from diffsynth.models.lora import GeneralLoRAFromPeft
from diffsynth.pipelines.wan_video import WanVideoPipeline
from diffsynth.scripts.test import DEFAULT_NEGATIVE_PROMPT

wan = base/'Wan-AI/Wan2.1-T2V-1.3B'
ckpt = base/'YOUSIKI/PanoWan/latest-lora.ckpt'
manager = ModelManager(device='cpu')
manager.load_models([str(wan/n) for n in ('diffusion_pytorch_model.safetensors',
    'models_t5_umt5-xxl-enc-bf16.pth','Wan2.1_VAE.pth')], torch_dtype=torch.bfloat16)
dit = manager.fetch_model('wan_video_dit')
adapter = torch.load(ckpt,map_location='cpu',weights_only=True)
targets = GeneralLoRAFromPeft().get_name_dict(adapter)
params = dict(dit.named_parameters())
if not targets or set(targets)-params.keys() or any(a not in adapter for b,a in targets.values()):
    raise RuntimeError('Adapter targets absent or incomplete')
probe = sorted(targets)[0]
before = params[probe].detach().clone()
manager.load_lora(str(ckpt),state_dict=adapter,lora_alpha=1.0)
if torch.equal(before, dict(dit.named_parameters())[probe]):
    raise RuntimeError('Panoramic adapter failed verification')
del adapter, before, params
pipe = WanVideoPipeline.from_model_manager(manager,torch_dtype=torch.bfloat16,device='cuda')
pipe.enable_vram_management(num_persistent_param_in_dit=None)
''')
src = (root.parents[1]/'dataset/build.py').read_text()
add(src[src.index('def boxes('):src.index('def clip(')]+(root/'review.py').read_text())
add('''prompt = ("Photorealistic full 360-degree equirectangular camera footage, eye level, "
          "fixed tripod, level horizon. Empty limestone courtyard with continuous arches "
          "on every side, textured paving beneath the camera, open sky overhead. Water "
          "flows from a fountain and olive leaves move in a light breeze. Natural exposure.")
negative = DEFAULT_NEGATIVE_PROMPT + ", people, faces, portraits, statues, CGI, drone shot, fisheye, borders"
seed = 73
torch.manual_seed(seed)
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
start = time.perf_counter()
frames = pipe(prompt=prompt, negative_prompt=negative, seed=seed, num_inference_steps=50,
              width=896,height=448,num_frames=81,tiled=True)
out = Path(tempfile.mkdtemp(prefix='private-360-',dir=Path.cwd()))
movie = out/'raw.mp4'
export(frames,movie)
torch.cuda.synchronize()
elapsed = time.perf_counter()-start
stats = inspect_video(movie)
stats.update(prompt=prompt,negative=negative,seed=seed,code=rev,models=models,
             adapter_probe=probe,targets=len(targets),steps=50,torch=torch.__version__,
             gpu=torch.cuda.get_device_name(),peak_MiB=torch.cuda.max_memory_allocated()/2**20,
             warm_model_to_file_seconds=elapsed,sha256=digest(movie),review='pending')
(out/'run.json').write_text(json.dumps(stats,indent=2,allow_nan=False))
print(out, stats['peak_MiB'],elapsed)
''')
(root/'text-to-360.ipynb').write_text(json.dumps(dict(nbformat=4,nbformat_minor=5,
    metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')),
    cells=cells),indent=1)+'\n')
