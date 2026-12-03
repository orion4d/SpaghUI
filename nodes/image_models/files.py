"""Local component selection; no writes or downloads in models/."""
from pathlib import Path
from app_paths import PROJECT_ROOT
import json
import subprocess
import sys
from app_paths import APP_ROOT

ROOT=PROJECT_ROOT/"models"
DEFAULTS={
 "klein4":("diffusion_models/flux-2-klein-4b-fp8.safetensors","text_encoders/qwen_3_4b_fp8_mixed.safetensors","vae/flux2-vae.safetensors"),
 "klein9":("diffusion_models/flux-2-klein-9b-fp8.safetensors","clip/qwen_3_8b_fp8mixed.safetensors","vae/flux2-vae.safetensors"),
 "qwen21":("diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors","text_encoders/qwen3vl_8b_int8_convrot.safetensors","vae/qwen_image_2.1_vae_bf16.safetensors"),
 "zimage":("diffusion_models/z_image_turbo_int8_convrot.safetensors","text_encoders/qwen_3_4b_fp8_mixed.safetensors","vae/ae.safetensors"),
 "moss":("unet/moss_image_sft_int8_convrot.safetensors","clip/qwen3.5_9b_w4a8_gptq.safetensors","vae/flux2-vae_small.safetensors"),
}
COMPONENTS=("transformer_path","text_encoder_path","vae_path")


def family_for(kind,variant):
    return "klein9" if kind=="klein" and variant=="9b" else "klein4" if kind=="klein" else kind


def defaults(kind,variant):
    family=family_for(kind,variant)
    if family not in DEFAULTS:raise ValueError("Choose a supported image model family.")
    values=list(DEFAULTS[family])
    if family=="qwen21" and variant=="standard":values[0]=values[0].replace("_turbo","")
    if family=="zimage" and variant=="base":values[0]=values[0].replace("_turbo","")
    if family=="moss" and variant=="base":values[0]="unet/moss_image_base.safetensors"
    return dict(zip(COMPONENTS,values))


def path(value,default):
    candidate=Path(value.strip() or default).expanduser()
    if not candidate.is_absolute():
        candidate=ROOT/candidate
        if not candidate.resolve().is_relative_to(ROOT.resolve()):raise ValueError("Use a path inside models, or an absolute file path.")
    if candidate.suffix.lower()!=".safetensors" or not candidate.is_file():
        raise ValueError(f"Model file not found: {candidate}. Select a local .safetensors file.")
    return candidate.resolve()


def listing(kind,variant):
    selected=defaults(kind,variant)
    result={}
    folders={"transformer_path":("diffusion_models","unet"),"text_encoder_path":("text_encoders","clip"),"vae_path":("vae",)}
    terms={"transformer_path":("klein",) if kind=="klein" else ("qwen_image_2.1",) if kind=="qwen21" else ("z_image","z-image") if kind=="zimage" else ("moss",),
           "text_encoder_path":("qwen",),"vae_path":("vae","ae.safetensors")}
    for component,roots in folders.items():
        names=[]
        for folder in roots:
            directory=ROOT/folder
            if not directory.is_dir():continue
            for file in directory.rglob("*.safetensors"):
                if file.is_file() and any(term in file.name.lower() for term in terms[component]):
                    names.append(file.relative_to(ROOT).as_posix())
        result[component]=sorted(set(names),key=str.casefold)
    return {"files":result,"defaults":selected}


def pick(value):
    initial=Path(value).parent if value and Path(value).is_absolute() else ROOT
    result=subprocess.run([sys.executable,str(APP_ROOT/"pick_directory.py"),str(initial),"Choose local model","checkpoint"],
                          capture_output=True,text=True,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    if result.returncode:raise ValueError("The file picker could not be opened.")
    chosen=json.loads(result.stdout)
    return {"path":chosen}
