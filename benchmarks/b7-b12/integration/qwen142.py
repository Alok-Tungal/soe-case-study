import zipfile
import struct
from pathlib import Path
import os,json,hashlib,threading
ROOT=Path.cwd()
P=ROOT/'results'/'oa_candidate'
def read(name):
    return json.loads((P/name).read_text(encoding='utf8'))
def factors():
    cfg=read('phase1/adapter_config.json')
    assert cfg['r']==16 and cfg['lora_alpha']==32 and not cfg['use_rslora'] and not cfg['use_dora']
    layers=read('layers.json')
    assert len(layers)==36
    for i in range(24):
        for k in ['gate_proj','up_proj','down_proj']:
            name=f'layers.{i}.mlp.{k}'
            prefix='base_model.model.model.'+name
            yield name,0,prefix+'.lora_A.weight',prefix+'.lora_B.weight',2.
    for i,s in enumerate(layers):
        assert s['rank']==16 and s['alpha']==32
        yield s['name'].removeprefix('base_model.model.model.'),1,f'{i}.lora_A',f'{i}.lora_B',2.
class Engine:
    def __init__(self):
        os.environ.update(HF_HUB_DISABLE_TELEMETRY='1',HF_HUB_DISABLE_SYMLINKS_WARNING='1')
        import torch
        from transformers import AutoModelForCausalLM,AutoTokenizer
        from safetensors.torch import load_file
        self.torch=torch
        torch.set_num_threads(min(6,os.cpu_count() or 2))
        cfg=read('run.json')
        assert cfg['base']=='Qwen/Qwen3.5-2B' and cfg['revision']=='15852e8c16360a2fea060d615a32b45270f8a8fc'
        self.tok=AutoTokenizer.from_pretrained(str(P/'tokenizer'),local_files_only=True,trust_remote_code=False)
        kw=dict(revision=cfg['revision'],dtype=torch.float16,device_map={'':0},use_safetensors=True,trust_remote_code=False,low_cpu_mem_usage=True)
        self.model=AutoModelForCausalLM.from_pretrained(cfg['base'],local_files_only=False,**kw)
        self.model.eval().requires_grad_(False)
        self.active='office'
        weights=[load_file(str(P/f)) for f in ['phase1/adapter_model.safetensors','delta.safetensors']]
        def hook(A,B,scale,index):
            def add(module,args,y):
                if self.active=='office' or (self.active=='phase1' and index==0):return y+((args[0].float()@A.T)@B.T*scale).to(y.dtype)
            return add
        for name,index,a,b,scale in factors():
            matches=[m for n,m in self.model.named_modules() if n.endswith('.'+name)]
            if len(matches)!=1:raise RuntimeError('Model layout mismatch: '+name)
            layer=matches[0]
            A,B=weights[index][a].float().cuda(),weights[index][b].float().cuda()
            assert A.shape==(16,layer.in_features) and B.shape==(layer.out_features,16)
            layer.register_forward_hook(hook(A,B,scale,index))
