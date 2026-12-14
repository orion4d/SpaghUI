"""Discovery for the native LTX family, without altering core dispatch."""
from .weights import identify

class LTX25Backend:
    label='LTX-2.5'

    @staticmethod
    def matches(checkpoint, keys, kind):
        role,_=identify(keys)
        return role in {'diffusion_model':('dit',),'text_encoder':('text',),'vae':('video','audio'),'latent_upscale_model':('upscaler',)}.get(kind,())

    @staticmethod
    def unavailable(*args, **kwargs):
        raise ValueError('LTX-2.5 uses dedicated audiovisual graph stages. Use the dedicated LTX-2.5 Text Encode, AV Latent, AV Sampler and AV Decode nodes.')

    begin=encode=sample=encode_image=decode=load_transformer=load_vae=unavailable

backend=LTX25Backend()
