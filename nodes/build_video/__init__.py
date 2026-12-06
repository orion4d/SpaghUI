"""Generic image sequence + optional audio to video, independent of diffusion."""
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
import math
import os
import re
import shutil
import subprocess

from PIL import Image
from graph_values import Series
from sound_values import Audio
from media_files import component, named_export, publishing_directory, subfolder
from utility_fields import choice, flag, number, slot, text, utility
from node_extensions import EditorContext, Routes, web

MAX_PREVIEW = 64 * 1024 * 1024
CODECS = {
    'libx264': ('.mp4', 'H.264 (CPU)'),
    'libx265': ('.mp4', 'H.265 / HEVC (CPU)'),
    'h264_nvenc': ('.mp4', 'H.264 (NVIDIA NVENC)'),
    'hevc_nvenc': ('.mp4', 'H.265 / HEVC (NVIDIA NVENC)'),
    'libvpx-vp9': ('.webm', 'VP9 (CPU)'),
    'libsvtav1': ('.mp4', 'AV1 (CPU)'),
}
PRESETS = {'fast': ('fast', 'p2', '6', '10'), 'balanced': ('medium', 'p4', '4', '8'),
           'quality': ('slow', 'p6', '2', '6')}


def encoder_args(codec, quality, preset):
    if codec not in CODECS or preset not in PRESETS or type(quality) is not int or not 0 <= quality <= 51:
        raise ValueError('Invalid video encoder settings.')
    cpu, nv, vp9, av1 = PRESETS[preset]
    if codec.endswith('_nvenc'):
        # CQ=0 means automatic rather than lossless for NVENC.
        return ['-c:v', codec, '-preset', nv, '-rc', 'vbr', '-cq', str(max(1, quality)), '-b:v', '0']
    if codec == 'libvpx-vp9':
        return ['-c:v', codec, '-crf', str(quality), '-b:v', '0', '-deadline', 'good', '-cpu-used', vp9]
    if codec == 'libsvtav1':
        return ['-c:v', codec, '-crf', str(quality), '-preset', av1]
    return ['-c:v', codec, '-crf', str(quality), '-preset', cpu]


def ffmpeg_run(args, checkpoint):
    # Poll instead of blocking indefinitely so Stop also cancels FFmpeg.
    with TemporaryDirectory(prefix='spagh-video-log-') as tmp:
        path = Path(tmp)/'stderr.txt'
        with path.open('wb') as err:
            process = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=err, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            try:
                while True:
                    checkpoint()
                    try:
                        status = process.wait(timeout=.2)
                        break
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if process.poll() is None:
                    process.kill(); process.wait()
        if status:
            with path.open('rb') as err:
                err.seek(max(0,path.stat().st_size-8192)); message=err.read().decode('utf-8','replace').strip()
            raise ValueError('FFmpeg video encoding failed. '+message)
    checkpoint()


def preview_timing(count, fps):
    # Use an audio sample clock and a movie clock that can represent the
    # video frame interval (e.g. 124/24 s) without millisecond rounding.
    rate = Fraction(str(fps)).limit_denominator(100000)
    samples = round(Fraction(count * 48000, 1) / rate)
    timescale = math.lcm(48000, rate.numerator)
    # FFmpeg's movie_timescale is a signed 32-bit integer.
    return samples, timescale if timescale <= 2_000_000_000 else 48000


def preview_audio_args(count, fps, bitrate):
    samples, _ = preview_timing(count, fps)
    return ['-af', f'aresample=48000,apad,atrim=end_sample={samples}',
            '-c:a', 'aac', '-ar', '48000', '-b:a', f'{bitrate}k']


def make_preview(ffmpeg, encoded, wav, count, fps, bitrate, target, checkpoint):
    # Keep the exported video bitstream intact. Only rebuild the preview's
    # audio and container clocks; do not encode the video a second time.
    args = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-n', '-i', str(encoded)]
    if wav is not None:
        args += ['-i', str(wav), '-map', '0:v:0', '-map', '1:a:0', *preview_audio_args(count, fps, bitrate)]
    else:
        args += ['-map', '0:v:0', '-an']
    args += ['-c:v', 'copy', '-movie_timescale', str(preview_timing(count, fps)[1]), '-movflags', '+faststart']
    ffmpeg_run([*args, str(target)], checkpoint)
    if not target.is_file() or not target.stat().st_size:
        raise ValueError('FFmpeg produced no video preview.')


def encode(ffmpeg, raw, wav, size, count, fps, codec, quality, preset, bitrate, target, checkpoint, *, proxy=False):
    width,height=size
    args=[ffmpeg,'-hide_banner','-loglevel','error','-nostdin','-n','-f','rawvideo','-pix_fmt','rgb24',
          '-video_size',f'{width}x{height}','-framerate',str(fps),'-i',str(raw)]
    if wav is not None:
        args += ['-i',str(wav),'-map','0:v:0','-map','1:a:0']
        if not proxy:
            args += ['-af','apad','-t',f'{count/fps:.9f}']
    else:
        args += ['-map','0:v:0','-an']
    filters=[]
    if proxy:
        filters.append("scale=w='min(1280,iw)':h='min(720,ih)':force_original_aspect_ratio=decrease")
    filters.append('pad=ceil(iw/2)*2:ceil(ih/2)*2')
    args += ['-vf',','.join(filters),*encoder_args(codec,quality,preset),'-pix_fmt','yuv420p']
    if wav is not None:
        if proxy:
            args += preview_audio_args(count, fps, bitrate)
        else:
            args += ['-c:a','libopus' if CODECS[codec][0]=='.webm' else 'aac','-b:a',f'{bitrate}k']
    if CODECS[codec][0]=='.mp4':
        args += ['-movflags','+faststart']
        if proxy:
            args += ['-movie_timescale',str(preview_timing(count, fps)[1])]
        if codec in ('libx265','hevc_nvenc'): args += ['-tag:v','hvc1']
    ffmpeg_run([*args,str(target)],checkpoint)
    if not target.is_file() or not target.stat().st_size:
        raise ValueError('FFmpeg produced no video.')


def build(frames, audio, fps, codec, quality, preset, bitrate, filename, save_video, *, checkpoint, node_context, folder=""):
    import soundfile as sf
    from color_models import display_image
    if not isinstance(frames, Series):
        if not isinstance(frames, Image.Image): raise ValueError('Connect an image sequence.')
        image=frames;frames=Series(1,lambda i:image)
    if not 1<=frames.length<=10000 or not math.isfinite(fps) or not 1<=fps<=120:
        raise ValueError('Video needs 1..10000 frames and 1..120 FPS.')
    if audio is not None and not isinstance(audio,Audio):
        raise ValueError('Connect a single audio stream.')
    encoder_args(codec,quality,preset)
    ffmpeg=shutil.which('ffmpeg')
    if not ffmpeg: raise ValueError('FFmpeg is required on PATH.')
    if not isinstance(folder,str) or len(folder)>512:
        raise ValueError('Subfolder must contain at most 512 characters.')
    folder=subfolder(folder.strip())
    filename=component(filename.strip() or 'Video')
    if Path(filename).suffix.lower() in {'.mp4','.webm'}: filename=component(Path(filename).stem)
    node_context.root.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='spagh-build-video-') as tmp:
        tmp=Path(tmp);raw=tmp/'frames.rgb';wav=None;size=None
        with raw.open('xb') as stream:
            for frame in frames:
                checkpoint()
                if not isinstance(frame,Image.Image): raise ValueError('Expected image frames.')
                frame=display_image(frame).convert('RGB')
                if size is None:
                    size=frame.size
                    if size[0]*size[1]>24_000_000: raise ValueError('Video frame exceeds 24 megapixels.')
                if frame.size!=size: raise ValueError('All video frames must have the same size.')
                stream.write(frame.tobytes())
        if audio is not None:
            wav=tmp/'audio.wav';sf.write(wav,audio.samples.T,audio.rate,format='WAV',subtype='FLOAT')
        result='Preview only'
        publishing=bool(save_video and publishing_directory() is not None)
        if publishing:
            encoded=tmp/('export'+CODECS[codec][0])
            encode(ffmpeg,raw,wav,size,frames.length,fps,codec,quality,preset,bitrate,encoded,checkpoint)
        # Browser-friendly H.264 preview even for exports in HEVC / VP9 / AV1.
        # Reuse the H.264 video stream but give the preview exact A/V clocks.
        preview=tmp/'preview.mp4'
        if publishing and codec in ('libx264','h264_nvenc') and encoded.stat().st_size<=MAX_PREVIEW:
            make_preview(ffmpeg,encoded,wav,frames.length,fps,bitrate,preview,checkpoint)
        if not preview.exists() or preview.stat().st_size>MAX_PREVIEW:
            preview.unlink(missing_ok=True)
            encode(ffmpeg,raw,wav,size,frames.length,fps,'libx264',26,'fast',128,preview,checkpoint,proxy=True)
        if preview.stat().st_size>MAX_PREVIEW:
            raise ValueError('Video preview exceeds 64 MiB. Reduce the duration or resolution.')
        checkpoint()
        if publishing:
            target,result=named_export(folder,filename,CODECS[codec][0],5,False)
            with encoded.open('rb') as src,target.open('xb') as dst: shutil.copyfileobj(src,dst)
        # Atomic cache replacement; previous successful preview survives encode failure.
        revision=uuid4().hex
        pending=node_context.root/('preview-'+revision+'.tmp')
        try:
            shutil.copyfile(preview,pending)
            checkpoint()
            pending.replace(node_context.root/'preview.mp4')
            node_context.save({'video_revision':revision,'frames':frames.length,'fps':fps,'width':size[0],
                               'height':size[1],'filename':result})
        finally:
            pending.unlink(missing_ok=True)
    return result


def _build_node(frames, audio, fps, quality, bitrate, codec, preset, filename, folder, save_video, **context):
    # Keep the public encoder signature and existing workflow keys unchanged.
    return build(frames, audio, fps, codec, quality, preset, bitrate, filename, save_video, folder=folder, **context)


NODE=replace(utility('Build Video','Video',_build_node,(
    slot('frames','Frames','image'),slot('audio','Audio','audio',optional=True),
    number('fps','FPS',24,minimum=1,maximum=120),
    number('quality','Quality (CRF / CQ)',18,minimum=0,maximum=51,step=1),
    number('bitrate','Audio bitrate (kbps)',192,minimum=32,maximum=512,step=1),
    choice('codec','Video codec','libx264',tuple((key,label) for key,(_,label) in CODECS.items())),
    choice('preset','Preset','fast',(('fast','Fast'),('balanced','Balanced'),('quality','Quality'))),
    text('filename','Filename','Video',maximum=80,socket=False),
    text('subfolder','Subfolder','',maximum=512,socket=False),flag('save_video','Save video',True,socket=False),
), (('out','Filename','text'),),category='Input and Output',icon='▶',terminal=True,collects=True,
    volatile=True,uses_checkpoint=True,description='Build a video from a native image sequence and optional audio. Preview in the node. Save using Run; MP4 or WebM depending on codec. Odd dimensions are padded to even.'),uses_node_context=True)

ROUTES=Routes()

@ROUTES.get('/api/build-video/state')
def state_route(request):
    """An unrendered node has no preview yet; that is a normal empty state."""
    import json
    context = EditorContext(request.query.get('cache', ''), request.query.get('node', ''))
    try:
        state = json.loads((context.root / 'state.json').read_text(encoding='utf-8'))
    except FileNotFoundError:
        return web.json_response({'ui': {}})
    if not isinstance(state, dict) or not isinstance(state.get('ui'), dict):
        raise ValueError('Invalid Build Video preview state.')
    if not (context.root / 'preview.mp4').is_file():
        return web.json_response({'ui': {}})
    return web.json_response({'ui': state['ui']})


@ROUTES.get('/api/build-video/preview')
def preview_route(request):
    context=EditorContext(request.query.get('cache',''),request.query.get('node',''))
    revision=request.query.get('v','')
    if not re.fullmatch(r'[a-f0-9]{32}',revision): raise ValueError('Invalid preview revision.')
    import json
    path=context.root/'preview.mp4'
    state=context.root/'state.json'
    if not path.is_file() or not state.is_file() or path.stat().st_size>MAX_PREVIEW:
        return web.json_response({'error':'Video preview not available.'},404)
    if json.loads(state.read_text(encoding='utf-8')).get('ui',{}).get('video_revision')!=revision:
        return web.json_response({'error':'Video preview has been replaced.'},404)
    # Let the browser seek and buffer using normal HTTP byte ranges.  Open
    # once so the range and its bytes refer to the same file descriptor.
    with path.open('rb') as stream:
        total=os.fstat(stream.fileno()).st_size
        if not 0 < total <= MAX_PREVIEW:
            return web.json_response({'error':'Video preview not available.'},404)
        headers={'Accept-Ranges':'bytes'}
        requested=getattr(request,'headers',{}).get('Range')
        start,end=0,total-1
        status=200
        if requested:
            match=re.fullmatch(r'bytes=([0-9]{0,16})-([0-9]{0,16})',requested.strip())
            if match and (match[1] or match[2]):
                if match[1]:
                    start=int(match[1])
                    if match[2]: end=min(end,int(match[2]))
                else:
                    start=max(0,total-int(match[2]))
            if not match or not (match[1] or match[2]) or not 0 <= start <= end < total:
                return web.Response(status=416,content_type='video/mp4',
                                    headers={**headers,'Content-Range':f'bytes */{total}'})
            status=206
            headers['Content-Range']=f'bytes {start}-{end}/{total}'
        stream.seek(start)
        body=stream.read(end-start+1)
    if json.loads(state.read_text(encoding='utf-8')).get('ui',{}).get('video_revision')!=revision:
        return web.json_response({'error':'Video preview has been replaced.'},404)
    return web.Response(body=body,status=status,content_type='video/mp4',headers=headers)
