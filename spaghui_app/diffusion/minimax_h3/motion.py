"""Motion context: continue a sampled H3 clip into the next one.

The tail of the previous clip becomes clean guides at the start of the next
clip: one video guide per latent frame, at its own pixel offset (0, 1, 5, 9,
13, ...), and its audio tail, aligned so that the carried audio ends where the
carried pictures end. The next clip re-generates those frames; the join drops
them (``trim`` frames) from its start.
"""
from .guides import FRAME_TIME, LATENT_FRAME_SPANS, latent_frame_offsets
from .values import AVLatent

CONTEXT_LENGTHS = (5, 22, 39, 56)


def latent_steps(frames):
    steps = covered = 0
    while covered < frames:
        covered += LATENT_FRAME_SPANS[steps % 5]
        steps += 1
    if covered != frames:
        raise ValueError(f'{frames} frames is not a whole number of H3 latent frames.')
    return steps


def motion_guides(previous, context_frames, audio_frames=0):
    """Return (video guides, audio guides, trim frames) from a sampled AV latent."""
    if not isinstance(previous, AVLatent) or previous.video is None:
        raise ValueError('Motion context needs the previous sampled H3 latent.')
    if context_frames not in CONTEXT_LENGTHS:
        raise ValueError('Context length must be 5, 22, 39 or 56 frames.')
    if type(audio_frames) is not int or not 0 <= audio_frames <= 240:
        raise ValueError('Audio context must be 0..240 frames (0 follows the video context).')
    video, audio = previous.video, previous.audio
    total = video.shape[2]
    steps = latent_steps(context_frames)
    if steps > total:
        raise ValueError(f'Motion context needs {steps} latent frames; the previous clip has {total}.')
    start = total - steps
    if start % 5:
        raise ValueError('The previous clip and the context length are out of H3 cycle phase.')
    video_guides = tuple((offset, video[:1, :, start + k:start + k + 1].detach().float().cpu().clone())
                         for k, offset in enumerate(latent_frame_offsets(steps)))
    # The 40 Hz audio grid rounds to whole latent frames; keep that signed
    # residual so the carried audio ends exactly with the carried pictures.
    audio_t = audio.shape[-1]
    ideal = FRAME_TIME * previous.geometry.frames
    overhang = audio_t - ideal if audio_t == round(ideal) and abs(audio_t - ideal) < .5 else 0.
    count = min(audio_t, round((audio_frames or context_frames) / 24 * 40))
    if count < 1:
        raise ValueError('The audio context is empty.')
    end = round(FRAME_TIME * context_frames + overhang) / FRAME_TIME
    audio_guides = ((end - count / FRAME_TIME, audio[..., audio_t - count:].detach().float().cpu().clone()),)
    return video_guides, audio_guides, context_frames
