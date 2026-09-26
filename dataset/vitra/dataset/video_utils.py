import ffmpeg
import decord
from skimage.color import gray2rgb
import numpy as np
import torch
from torchvision import transforms
from PIL import Image
import random
from functools import lru_cache
import hashlib

def save_video(images, path='temp.mp4', crf=18, frame_rate=25):
    # Render the images as the gif:
    height, width, _ = images[0].shape
    out = (
        ffmpeg
        .input('pipe:0', format='rawvideo', pix_fmt='rgb24', s='{}x{}'.format(width, height))
        .output(path, reset_timestamps=1,
                **{
                    'preset': 'medium',
                    'b:v': '0',
                    'c:v':'libx264',
                    'crf': str(crf),
                    })
        .overwrite_output()
        .run_async(quiet=True, pipe_stdin=True, pipe_stderr=True)
    )
    for frame in images:
        out.stdin.write(frame.tobytes())
    out.stdin.close()
    out.wait()

def get_video_length(name):
    video_reader = decord.VideoReader(name, ctx=decord.cpu(0), num_threads=1)
    num_frames = len(video_reader)
    del video_reader
    return num_frames


def _make_frame_cache_key(video_path, frame_indices):
    """为视频帧组合生成缓存key
    
    Args:
        video_path: 视频文件路径
        frame_indices: 帧索引列表
    
    Returns:
        唯一的缓存key字符串
    """
    # 使用视频路径 + 帧索引的哈希值作为key
    frame_str = ','.join(map(str, sorted(frame_indices)))
    hash_obj = hashlib.md5(f"{video_path}:{frame_str}".encode())
    return hash_obj.hexdigest()


# 全局缓存：缓存最近访问的视频帧组合
# 每个缓存项约100-500KB（取决于帧数），总共约50MB-250MB
_video_frame_cache = {}
_cache_max_size = 512  # 默认512，可通过set_video_cache_size()修改
_cache_access_order = []  # 用于LRU排序


def set_video_cache_size(size):
    """设置视频帧缓存大小
    
    Args:
        size: 缓存大小（缓存项数量）
    """
    global _cache_max_size
    _cache_max_size = size
    print(f"✅ 视频帧缓存大小设置为: {size}")


def _get_cached_video_frames(video_path, frame_indices):
    """从缓存获取视频帧，如果不存在则返回None
    
    Args:
        video_path: 视频文件路径
        frame_indices: 帧索引列表
    
    Returns:
        缓存的视频帧 numpy array 或 None
    """
    global _video_frame_cache, _cache_access_order
    
    cache_key = _make_frame_cache_key(video_path, frame_indices)
    
    if cache_key in _video_frame_cache:
        # 缓存命中，更新访问顺序
        _cache_access_order.remove(cache_key)
        _cache_access_order.append(cache_key)
        return _video_frame_cache[cache_key]
    
    return None


def _cache_video_frames(video_path, frame_indices, video_frames):
    """将视频帧存入缓存
    
    Args:
        video_path: 视频文件路径
        frame_indices: 帧索引列表
        video_frames: 要缓存的视频帧 numpy array
    """
    global _video_frame_cache, _cache_access_order, _cache_max_size
    
    cache_key = _make_frame_cache_key(video_path, frame_indices)
    
    # 如果缓存已满，移除最旧的项
    if len(_video_frame_cache) >= _cache_max_size:
        oldest_key = _cache_access_order.pop(0)
        del _video_frame_cache[oldest_key]
    
    # 添加到缓存
    _video_frame_cache[cache_key] = video_frames.copy()  # 复制一份以避免修改
    _cache_access_order.append(cache_key)


def load_video_decord(name, 
                      frame_index=None, 
                      num_random=2, 
                      load_full_video=False, 
                      sampling_step=1, 
                      max_frame_cnt=5,
                      is_continuous=False,
                      rotation=False,
                      st_list=None,
                      crop_size=None,
                      use_cache=True,  # 新增：是否使用缓存
                      ):
    """加载视频帧，支持LRU缓存以减少重复解码
    
    Args:
        name: 视频文件路径
        frame_index: 要加载的帧索引列表
        use_cache: 是否使用缓存（默认True）
        ... 其他参数保持不变
    
    Returns:
        video: numpy array of shape (num_frames, H, W, 3)
        frame_index: 实际加载的帧索引列表
    """
    # 如果frame_index已指定且启用缓存，尝试从缓存获取
    if use_cache and frame_index is not None and not rotation and crop_size is None:
        cached_frames = _get_cached_video_frames(name, frame_index)
        if cached_frames is not None:
            return cached_frames, frame_index
    
    # 缓存未命中，执行正常解码
    # 使用CPU上下文和单线程，避免多线程解码器冲突
    video_reader = decord.VideoReader(name, ctx=decord.cpu(0), num_threads=1)
    num_frames = len(video_reader)
    if frame_index is None:
        if load_full_video:
            if sampling_step > 0:
                frame_index = list(range(0, num_frames, sampling_step))[:max_frame_cnt]
            else:
                # get max_frame_cnt indexs from range [0, num_frames) uniformly
                frame_index = np.linspace(0, num_frames, max_frame_cnt + 1, endpoint=False)[1:]
                frame_index = list(np.round(frame_index).astype(np.int32))
        else:
            if is_continuous:
                if st_list is not None:
                    st = np.random.choice(st_list)
                else:
                    st = np.random.randint(0, num_frames - num_random)
                frame_index = list(range(st, st + num_random))
            else:
                if st_list is not None:
                    frame_index = np.random.choice(st_list, replace=False, size=num_random)
                else:
                    frame_index = np.random.choice(num_frames, replace=False, size=num_random)
    video = video_reader.get_batch(frame_index).asnumpy()
    if len(video.shape) == 3:
        video = np.array([gray2rgb(frame) for frame in video])
    if video.shape[-1] == 4:
        video = video[..., :3]
    if rotation:
        video = np.flip(np.transpose(video, (0, 2, 1, 3)), axis=2)
    if crop_size is not None:
        video = center_crop_video(video, crop_size=(crop_size, crop_size))
    del video_reader
    
    # 将解码结果存入缓存（仅当frame_index已指定且未进行rotation/crop时）
    if use_cache and frame_index is not None and not rotation and crop_size is None:
        _cache_video_frames(name, frame_index, video)
    
    return video, frame_index

def center_crop_video(video, crop_size= (256, 256) ):
    """
    Args:
        video (numpy.ndarray): (num_frames, height, width, channels)
        crop_size (a,b): 256x256
    Returns:
        numpy.ndarray: (num_frames, a, b, channels)
    """
    num_frames, height, width, channels = video.shape

    if height < crop_size[0] or width < crop_size[1]:
        raise ValueError("Video dimensions must be at least the cropped size.")

    start_y = (height - crop_size[0]) // 2
    start_x = (width - crop_size[1]) // 2

    cropped_video = video[:, start_y:start_y + crop_size[0], start_x:start_x + crop_size[1], :]

    return cropped_video