"""抠图：使用 rembg 去除背景，输出透明 PNG，并裁剪到主体边界。可选像素化。"""
import os
import io
import threading
import concurrent.futures

from PIL import Image

# onnxruntime 的 session.run() 跨线程调用会 C++ segfault（进程直接挂，Python
# try/except 抓不住）。锁只能串行化、不能解决"session 在 A 线程创建、B 线程调用"
# 的跨线程问题。彻底方案：用一个专用的单线程 executor，所有抠图都提交到这个
# 唯一 worker 线程执行 —— session 永远在同一线程创建和使用。
_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
    max_workers=1, thread_name_prefix="rembg"
)
_SESSION = None

# u2net 抠图模型：rembg 默认从 GitHub 拉，国内经常超时。这里先用国内镜像兜底。
_U2NET_MD5 = "60024c5c889badc19c04ad937298a77b"
_U2NET_MIRRORS = [
    "https://hf-mirror.com/tomjackson2023/rembg/resolve/main/u2net.onnx",
    "https://gh-proxy.com/https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx",
]


def _u2net_path() -> str:
    return os.path.join(os.path.expanduser("~"), ".u2net", "u2net.onnx")


def ensure_u2net():
    """确保抠图模型已在本地；缺失时走国内镜像下载，避免首次抠图卡在 GitHub 超时。"""
    path = _u2net_path()
    if os.path.exists(path) and os.path.getsize(path) > 100 * 1024 * 1024:
        return path

    import hashlib
    import requests

    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".download"
    for url in _U2NET_MIRRORS:
        try:
            h = hashlib.md5()
            with requests.get(url, stream=True, timeout=(10, 180)) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            h.update(chunk)
            if h.hexdigest() != _U2NET_MD5:
                raise ValueError("模型校验失败")
            os.replace(tmp, path)
            return path
        except Exception:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
    return None


def _get_session():
    """复用同一个 rembg session，避免每次抠图都重新加载模型。"""
    global _SESSION
    if _SESSION is None:
        ensure_u2net()
        from rembg.session_factory import new_session
        _SESSION = new_session("u2net")
    return _SESSION


def _remove_impl(data: bytes) -> bytes:
    """在专属 worker 线程内执行抠图（session 只在此线程创建/使用）。"""
    from rembg import remove
    return remove(data, session=_get_session())


def _remove_locked(data: bytes) -> bytes:
    """把抠图提交到专用单线程 executor，阻塞等待结果。

    这样无论从哪个 Qt 线程调用，实际抠图都落在同一个 rembg worker 线程，
    彻底避免 onnxruntime 跨线程 segfault。
    """
    return _EXECUTOR.submit(_remove_impl, data).result()


def _keep_largest(img, ratio: float = 0.03) -> Image.Image:
    """只保留面积够大的主体区域，去掉孤立的碎片（比如整屏截图里的界面白框）。

    同一角色连在一起的部分属于一个连通域，会整体保留；零散小块（背景残余、
    界面边框）会被清掉。ratio 是"小于最大连通域 3% 就丢弃"。
    """
    try:
        import numpy as np
        from scipy import ndimage

        alpha = np.array(img.getchannel("A"))
        mask = alpha > 20
        if not mask.any():
            return img
        labels, count = ndimage.label(mask)
        if count <= 1:
            return img
        sizes = ndimage.sum(mask, labels, range(1, count + 1))
        biggest = float(sizes.max()) if len(sizes) else 0.0
        keep = np.zeros_like(mask)
        for i, size in enumerate(sizes, start=1):
            if biggest and float(size) >= biggest * ratio:
                keep |= labels == i
        new_alpha = np.where(keep, alpha, 0).astype(np.uint8)
        out = img.copy()
        out.putalpha(Image.fromarray(new_alpha, mode="L"))
        return out
    except Exception:
        return img  # 处理失败不影响主流程


def remove_background(image_path: str, out_path: str, pixelate: bool = False,
                      pixel_size: int = 12, retro: bool = False,
                      flatten_to_white: bool = False, pad_ratio: float = 0.0) -> str:
    """去背景并保存透明 PNG。返回输出路径。首次调用会下载模型(~170MB)。

    pixelate=True 且 retro=True 时输出经典 8bit 复古风（颜色量化 + 粗像素块）。
    flatten_to_white=True 时输出白底不透明图（用作 AI 重绘的干净参考图）。
    pad_ratio > 0 时在四周留白（比例）。
    """
    with open(image_path, "rb") as f:
        data = f.read()

    out = _remove_locked(data)

    img = Image.open(io.BytesIO(out)).convert("RGBA")
    img = _keep_largest(img)

    # 裁剪到非透明区域，去掉多余留白
    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)

    if pad_ratio > 0:
        w, h = img.size
        pad = int(max(w, h) * pad_ratio)
        canvas = Image.new("RGBA", (w + pad * 2, h + pad * 2), (255, 255, 255, 0))
        canvas.paste(img, (pad, pad), img)
        img = canvas

    if flatten_to_white:
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        bg.alpha_composite(img)
        img = bg

    if pixelate:
        img = _pixelate_retro(img, pixel_size) if retro else _pixelate(img, pixel_size)

    img.save(out_path, "PNG")
    return out_path


def make_white_reference(image_path: str, out_path: str) -> str:
    """把任意图（含整屏截图）抠成干净角色 + 纯白背景，作为 AI 重绘的参考图。

    这样即使原图里有界面、按钮、文字，也不会被 AI 带进新图。
    """
    return remove_background(image_path, out_path, flatten_to_white=True,
                             pad_ratio=0.10)


def process_frame_bytes(frame_bytes: bytes, pixelate: bool = False,
                        pixel_size: int = 12, retro: bool = False) -> bytes:
    """处理单帧图片字节：抠图 + 可选像素化。返回透明 PNG 字节。

    用于图像生成的多帧动画，每帧单独抠图。
    """
    out = _remove_locked(frame_bytes)
    img = Image.open(io.BytesIO(out)).convert("RGBA")
    img = _keep_largest(img)

    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)

    if pixelate:
        img = _pixelate_retro(img, pixel_size) if retro else _pixelate(img, pixel_size)

    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def _pixelate(img: Image.Image, pixel_size: int) -> Image.Image:
    """普通像素化：缩小到 pixel_size 倍块状，再最近邻放大回原尺寸。"""
    w, h = img.size
    small_w = max(1, w // pixel_size)
    small_h = max(1, h // pixel_size)
    small = img.resize((small_w, small_h), Image.NEAREST)
    return small.resize((w, h), Image.NEAREST)


def _pixelate_retro(img: Image.Image, pixel_size: int,
                    colors: int = 32) -> Image.Image:
    """8bit 复古像素化：颜色量化到有限调色板 + 粗像素块，红白机游戏质感。

    先量化颜色（减少到 colors 色），再块状化，边缘锐利。
    """
    # 1. 颜色量化（保留 alpha 通道）
    rgba = img.convert("RGBA")
    # 分离 alpha，对 RGB 部分量化
    rgb = rgba.convert("RGB")
    quantized = rgb.quantize(colors=colors, method=Image.MEDIANCUT, dither=Image.NONE)
    quantized = quantized.convert("RGB")
    # 把 alpha 通道盖回去
    quantized.putalpha(rgba.getchannel("A"))

    # 2. 粗像素块化
    w, h = quantized.size
    small_w = max(1, w // pixel_size)
    small_h = max(1, h // pixel_size)
    small = quantized.resize((small_w, small_h), Image.NEAREST)
    return small.resize((w, h), Image.NEAREST)


def is_image(path: str) -> bool:
    return path.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp"))
