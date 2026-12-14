"""Local edit restoration, based on the published Ideogram difference method.
A changed area is estimated from RGB differences, not from semantic segmentation.
"""
import math
import numpy as np
from PIL import Image


def snapback(image, reference, *, enabled=True, threshold=15., blur=8., feather=60., shade_match=True, mask=None, check=lambda:None):
    if not enabled:
        return image
    if not isinstance(image, Image.Image) or not isinstance(reference, Image.Image):
        raise ValueError('Snapback needs an edit and its first reference image.')
    if any(not math.isfinite(float(x)) or float(x)<0 for x in (threshold,blur,feather)) or threshold>255 or blur>64 or feather>512:
        raise ValueError('Invalid Snapback threshold, blur or feather.')
    # Only restore when the edit and reference have the same canvas. An edit
    # generated on the snapped reference grid can be resized back safely.
    w,h=reference.size
    if image.size!=reference.size:
        if image.size!=(w//32*32,h//32*32):
            return image
        image=image.resize(reference.size,Image.Resampling.BICUBIC)
    import cv2
    check()
    original=np.asarray(reference.convert('RGB'),dtype=np.uint8)
    edited=np.asarray(image.convert('RGB'),dtype=np.uint8)
    diff=np.abs(edited.astype(np.float32)-original).mean(axis=-1)
    if blur:
        diff=cv2.GaussianBlur(diff,(0,0),float(blur))
    core=diff>=threshold
    if mask is not None:
        if not isinstance(mask,Image.Image):raise ValueError('Snapback mask must be an image.')
        core |= np.asarray(mask.convert('L').resize((w,h),Image.Resampling.NEAREST))>127
    if not core.any():return reference.convert('RGB')
    if core.all():return image.convert('RGB')
    check()
    dist=cv2.distanceTransform((~core).astype(np.uint8),cv2.DIST_L2,5)
    alpha=np.clip(1-dist/feather,0,1) if feather else core.astype(np.float32)
    if feather:alpha=alpha*alpha*(3-2*alpha)
    if shade_match:
        radius=max(round(feather),1)
        # Same elliptical neighborhood as the reference method.
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1))
        ring=cv2.dilate(core.astype(np.uint8),kernel).astype(bool)&~core
        if np.count_nonzero(ring)>50:
            a=cv2.cvtColor(edited.astype(np.float32)/255,cv2.COLOR_RGB2LAB)
            b=cv2.cvtColor(original.astype(np.float32)/255,cv2.COLOR_RGB2LAB)
            a+=b[ring].mean(axis=0)-a[ring].mean(axis=0)
            edited=np.rint(np.clip(cv2.cvtColor(a,cv2.COLOR_LAB2RGB),0,1)*255).astype(np.uint8)
    check()
    result=original.astype(np.float32)+(edited.astype(np.float32)-original)*alpha[...,None]
    return Image.fromarray(np.rint(result).clip(0,255).astype(np.uint8),'RGB')
