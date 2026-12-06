"""H3 multimodal Qwen conditioning, separate from the validated text-only path."""
import torch
from .text_encoder import tokenize_prompt


def image_layout(prompt, images, *, tokenize=tokenize_prompt, media=None):
    """images: sequence of (merged features, three DeepStack tensors, patch grid).
    Return token IDs, positions [N,3], tags, and feature spans. H3 image refs
    are prefixed without a chat template; media may include timed video frames and audio placeholders.
    """
    ids=[]; coords=[]; tags=[]; spans=[]; cursor=0
    def text(seq,tag=1):
        nonlocal cursor
        ids.extend(seq); coords.extend([(i,i,i) for i in range(cursor,cursor+len(seq))]); tags.extend([tag]*len(seq)); cursor+=len(seq)
    def vision(feature):
        merged,deep,grid=feature
        gh,gw=grid; h,w=gh//2,gw//2; n=h*w
        if min(gh,gw)<2 or gh%2 or gw%2 or merged.ndim!=2 or len(merged)!=n or len(deep)!=3 or any(d.shape!=merged.shape for d in deep): raise ValueError('Invalid image embedding layout.')
        nonlocal cursor
        text([151652],0)
        start=len(ids); ids.extend([151655]*n); tags.extend([0]*n)
        coords.extend((cursor,cursor+y,cursor+x) for y in range(h) for x in range(w)); cursor+=max(h,w)
        spans.append((start,start+n,merged,deep)); text([151653],0)
    if media is None:
        for i,feature in enumerate(images):
            text(tokenize(f'<Picture {i+1}>: ')); vision(feature)
    else:
        counts={'image':0,'video':0,'audio':0}
        for kind,features in media:
            counts[kind]+=1
            name={'image':'Picture','video':'Video','audio':'Audio'}[kind]
            text(tokenize(f'<{name} {counts[kind]}>: '))
            if kind=='image': vision(features)
            elif kind=='video':
                for timestamp,feature in features:
                    text(tokenize(f'<{timestamp:.1f} seconds>')); vision(feature)
    if prompt: text(tokenize(prompt))
    if not ids: text([151643])
    if len(ids)>4096: raise ValueError('Multimodal prompt exceeds the 4096-token limit.')
    return torch.tensor(ids),torch.tensor(coords),torch.tensor(tags),spans


def multimodal_rope(positions,spec):
    if positions.ndim!=2 or positions.shape[1]!=3 or spec.head_dim!=128: raise ValueError('Expected Qwen3-VL 128-dimension mRoPE.')
    inv=spec.theta**(-torch.arange(64,device=positions.device,dtype=torch.float32)/64)
    axis=torch.zeros(64,dtype=torch.long,device=positions.device); axis[1:60:3]=1; axis[2:60:3]=2
    angles=positions[:,axis].float()*inv
    return angles.cos(),angles.sin()


def encode_images(tower,layout,device,*,progress=lambda i,n:None):
    ids,positions,tags,spans=layout
    ids=ids.to(device); x=tower.embedding(ids).to(tower.compute_dtype)
    for a,b,merged,_ in spans: x[a:b]=merged.to(x)
    cos,sin=multimodal_rope(positions.to(device),tower.spec)
    for i,layer in enumerate(tower.layers):
        x=layer(x,cos,sin)
        if i<3:
            for a,b,_,deep in spans: x[a:b]+=deep[i].to(x)
        progress(i+1,len(tower.layers))
    return x,tags.to(device)
