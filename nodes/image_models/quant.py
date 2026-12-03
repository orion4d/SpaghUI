"""Lazy checkpoint remapping with packed FP8, ConvRot INT8 and W4A8 projections."""
from dataclasses import dataclass
import json
import math
import torch
from torch import nn
from safetensors import safe_open

from diffusion.convrot import ConvRotLinear, ConvRotEmbedding
from diffusion.krea2_weights import ScaledLinear


@dataclass
class Ref:
    name: str = ""
    shape: tuple = ()
    op: str = ""
    args: tuple = ()

    @property
    def ndim(self):
        return len(self.shape)

    def __getitem__(self, index):
        if not isinstance(index, tuple): index = (index,)
        shape = []
        for axis, length in enumerate(self.shape):
            item = index[axis] if axis < len(index) else slice(None)
            if isinstance(item, int): continue
            start, stop, step = item.indices(length)
            shape.append(len(range(start, stop, step)))
        return Ref(shape=tuple(shape), op="index", args=(self, index))

    def chunk(self, count, dim=0):
        size = math.ceil(self.shape[dim] / count)
        return tuple(self.narrow(dim, start, min(size, self.shape[dim]-start))
                     for start in range(0, self.shape[dim], size))

    def narrow(self, dim, start, length):
        shape = list(self.shape); shape[dim] = length
        return Ref(shape=tuple(shape), op="narrow", args=(self, dim, start, length))

    def squeeze(self, dim=None):
        shape = tuple(n for i,n in enumerate(self.shape) if n != 1 or dim is not None and i != dim % len(self.shape))
        return Ref(shape=shape, op="reshape", args=(self, shape))

    def reshape(self, *shape):
        if len(shape)==1 and isinstance(shape[0],(tuple,list)):shape=tuple(shape[0])
        return Ref(shape=tuple(shape), op="reshape", args=(self, tuple(shape)))

    @classmethod
    def __torch_function__(cls, function, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if function is torch.chunk:
            return args[0].chunk(args[1], kwargs.get("dim", 0))
        if function is torch.cat:
            values=tuple(args[0]); dim=kwargs.get("dim", args[1] if len(args)>1 else 0)
            shape=list(values[0].shape);shape[dim]=sum(value.shape[dim] for value in values)
            return cls(shape=tuple(shape),op="cat",args=(values,dim))
        return NotImplemented

    def tensor(self, checkpoint):
        if not self.op:return checkpoint.get_tensor(self.name)
        if self.op=="index":
            ref,index=self.args;return ref.tensor(checkpoint)[index]
        if self.op=="narrow":
            ref,dim,start,length=self.args;return ref.tensor(checkpoint).narrow(dim,start,length)
        if self.op=="reshape":
            ref,shape=self.args;return ref.tensor(checkpoint).reshape(shape)
        if self.op=="cat":
            refs,dim=self.args;return torch.cat([ref.tensor(checkpoint) for ref in refs],dim=dim)
        raise ValueError("Unsupported checkpoint remapping operation.")


def references(checkpoint):
    return {name:Ref(name,tuple(checkpoint.get_slice(name).get_shape())) for name in checkpoint.keys()
            if not any(name.endswith(suffix) for suffix in
                       (".comfy_quant",".weight_scale",".weight_scale_2",".input_scale",".weight_s_rel",
                        ".weight_s_channel",".weight_codebook",".weight_correction"))}


def packed(ref, checkpoint):
    if not ref.op:
        if not ref.name.endswith(".weight"):return None
        prefix=ref.name[:-7];keys=checkpoint.keys()
        if prefix+".comfy_quant" in keys:
            spec=json.loads(bytes(checkpoint.get_tensor(prefix+".comfy_quant").tolist()).decode("utf-8"))
        elif prefix+".weight_scale" in keys:
            spec={"format":"float8_e4m3fn"}
        else:return None
        return ref.tensor(checkpoint), prefix, spec
    if ref.op=="narrow":
        source,dim,start,length=ref.args
        result=packed(source,checkpoint)
        if result is None:return None
        weight,prefix,spec=result
        if dim!=0:raise ValueError("Packed projections may only be split along output channels.")
        spec={**spec,"_slice":(start,length)}
        # All converter splits are direct children of a checkpoint tensor.
        return weight.narrow(0,start,length),prefix,spec
    if ref.op=="cat":
        # Flux swaps output modulation rows; the source uses one shared FP8 scale.
        refs,dim=ref.args;parts=[packed(item,checkpoint) for item in refs]
        if any(item is None for item in parts):return None
        if dim!=0 or len({item[1] for item in parts})!=1:raise ValueError("Unsupported packed concatenation.")
        spec={**parts[0][2],"_cat":True};spec.pop("_slice",None)
        return torch.cat([item[0] for item in parts],dim=0),parts[0][1],spec
    return None


class NVFP4Linear(nn.Module):
    def __init__(self, weight, checkpoint, prefix, in_features, out_features, bias, spec):
        super().__init__();self.in_features=in_features;self.out_features=out_features
        scale=checkpoint.get_tensor(prefix+".weight_scale")
        if "_slice" in spec:
            start,length=spec["_slice"];scale=scale.narrow(0,start,length)
        self.register_buffer("weight",weight)
        self.register_buffer("block_scale",scale)
        self.register_buffer("scale",checkpoint.get_tensor(prefix+".weight_scale_2"))
        self.register_buffer("bias",bias)

    def forward(self,values):
        from comfy_kitchen import dequantize_nvfp4
        weight=dequantize_nvfp4(self.weight,self.scale,self.block_scale,values.dtype)
        return torch.nn.functional.linear(values,weight[:self.out_features,:self.in_features],
                 self.bias.to(values.dtype) if self.bias is not None else None)


class W4A8Linear(nn.Module):
    def __init__(self, checkpoint, prefix, spec, in_features, out_features, bias):
        super().__init__();self.in_features=in_features;self.out_features=out_features
        self.group_size=spec.get("group_size",16);self.convrot_groupsize=spec.get("convrot_groupsize",256)
        for key in ("weight","weight_s_rel","weight_s_channel","weight_codebook"):
            self.register_buffer(key,checkpoint.get_tensor(prefix+"."+key))
        correction=prefix+".weight_correction"
        self.register_buffer("correction",checkpoint.get_tensor(correction) if correction in checkpoint.keys() else None)
        self.register_buffer("bias",bias)

    def forward(self, values):
        from comfy_kitchen import w4a8_int8_linear
        result=w4a8_int8_linear(values.reshape(-1,self.in_features).contiguous(),self.weight,
              self.weight_s_rel,self.weight_s_channel,codebook=self.weight_codebook,correction=self.correction,
              bias=self.bias.to(values.dtype) if self.bias is not None else None,
              group_size=self.group_size,convrot_groupsize=self.convrot_groupsize,out_dtype=values.dtype)
        return result.reshape(*values.shape[:-1],self.out_features)


def load_module(model, checkpoint, mapping, check=lambda:None, *, dtype=torch.bfloat16):
    for index,(name,module) in enumerate(list(model.named_modules())):
        if index%16==0:check()
        if not isinstance(module,(nn.Linear,nn.Embedding)):continue
        reference=mapping.get(name+".weight")
        if reference is None:continue
        pack=packed(reference,checkpoint)
        if pack is None:continue
        weight,prefix,spec=pack;kind=spec.get("format")
        bias=mapping.get(name+".bias")
        bias=bias.tensor(checkpoint).to(dtype) if bias else None
        if kind=="nvfp4":
            loaded=NVFP4Linear(weight,checkpoint,prefix,module.in_features,module.out_features,bias,spec)
        elif kind=="asym_w4a8_int8":
            loaded=W4A8Linear(checkpoint,prefix,spec,module.in_features,module.out_features,bias)
        else:
            scale=checkpoint.get_tensor(prefix+".weight_scale").float()
            if "_slice" in spec and scale.numel()>1:
                start,length=spec["_slice"];scale=scale.narrow(0,start,length)
            if kind=="int8_tensorwise" and spec.get("convrot",spec.get("params",{}).get("convrot",False)):
                cls=ConvRotEmbedding if isinstance(module,nn.Embedding) else ConvRotLinear
                loaded=cls(weight,scale,bias,spec.get("convrot_groupsize",256))
            elif kind in {"float8_e4m3fn","int8_tensorwise"} and isinstance(module,nn.Linear):
                loaded=ScaledLinear(weight,scale,bias)
            else:raise ValueError(f"Unsupported packed projection {prefix}: {kind}")
        if isinstance(module,nn.Linear) and (loaded.in_features,loaded.out_features)!=(module.in_features,module.out_features):
            raise ValueError(f"Packed projection shape mismatch: {prefix}")
        loaded.compute_dtype=dtype
        model.set_submodule(name,loaded)
    for index,(name,target) in enumerate(model.state_dict().items()):
        if index%32==0:check()
        if not target.is_meta:continue
        reference=mapping.get(name)
        if reference is None:raise ValueError("Missing model tensor: "+name)
        value=reference.tensor(checkpoint)
        if value.ndim==5 and target.ndim==4 and value.shape[2]==1:value=value.squeeze(2)
        if tuple(value.shape)!=tuple(target.shape):
            raise ValueError(f"Shape mismatch for {name}: {tuple(value.shape)} vs {tuple(target.shape)}")
        value=value.to(dtype=dtype if value.is_floating_point() else target.dtype,device="cpu")
        parent,key=name.rsplit(".",1) if "." in name else ("",name)
        owner=model.get_submodule(parent) if parent else model
        if key in owner._parameters:owner._parameters[key]=nn.Parameter(value,requires_grad=False)
        else:owner._buffers[key]=value
    return model.eval().requires_grad_(False)
