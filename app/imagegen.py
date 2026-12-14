"""图像生成：3D 立体化重绘 + 动作帧生成。

支持两种接口协议：
- dashscope：阿里百炼原生 multimodal-generation（qwen-image 系列），支持参考图，
  能把用户上传的形象重绘成 3D 卡通风，并生成同一角色的多帧动作。
- openai：OpenAI 兼容的 /images/generations（仅文生图，无参考图）。
"""
import base64
import json

import requests

DASHSCOPE_URL = (
    "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
)
DASHSCOPE_PATH = "/api/v1/services/aigc/multimodal-generation/generation"


def _dashscope_url(cfg) -> str:
    """图像接口地址：新账号给了业务空间专属域名（ws-xxx.maas.aliyuncs.com）时用它。

    百炼的 DashScope 公共域名在逐步迁移，专属域名的原生接口路径同样在 /api/v1 下。
    """
    base = (getattr(cfg, "base_url", "") or "").rstrip("/")
    if "maas.aliyuncs.com" in base:
        host = base.split("/compatible-mode")[0].split("/api/v1")[0]
        return host + DASHSCOPE_PATH
    return DASHSCOPE_URL

# 忠实版：只加 3D 立体渲染，脸和头发尽量一比一复刻原图
FAITHFUL_3D_PROMPT = (
    "以参考图这张照片为唯一依据，重制成 3D 手办级别的立体人物："
    "严格保留这个人的脸型轮廓、鼻梁高度与鼻头形状、鼻翼宽度、眼睛形状与眼角、"
    "眉毛走向、嘴唇厚度与唇形、下颌线、发际线形状，以及每一缕头发的走向、长度和蓬松度，"
    "还有肤色、服装款式与颜色。必须是同一个人、同一角度、同一构图。"
    "禁止美颜、禁止换脸、禁止改发型、禁止年轻化、禁止加滤镜。"
    "只加入立体渲染：柔和的顶部光与轮廓光、真实皮肤与毛呢布料质感、"
    "鼻下与下巴与发梢的自投影。纯白色背景。"
)

# 卡通版：改成皮克斯 / 泡泡玛特那种更强的卡通立体风格
CARTOON_3D_PROMPT = (
    "把图中的角色重新绘制成高质量 3D 卡通渲染风格：圆润的立体体积、柔和的自投影、"
    "清晰的材质高光和边缘受光，像皮克斯动画或泡泡玛特手办那种立体质感。"
    "只画这个角色本身，忽略并删除原图里的任何界面、窗口、按钮、文字和边框。"
    "背景必须是纯净的白色（#FFFFFF），角色正面、全身完整入镜，姿态自然放松。"
    "严格保留原角色的颜色、造型比例、五官、发型与服饰，不要改变长相和配色。"
)

RESTYLE_3D_PROMPT = FAITHFUL_3D_PROMPT

ACTION_PHASES = ["起始姿势", "动作中段", "动作高潮", "收尾姿势"]

# 能被"降级成本地抠图"兜住的错误关键词：账号欠费、被限制、额度不足
_FALLBACK_HINTS = (
    "overdue", "arrearage", "access denied", "good standing", "insufficient",
    "quota", "balance", "not enough", "payment", "recharge", "disabled",
)


class ImageGenError(ValueError):
    """图像生成失败。fallback_ok=True 表示可以退回本地抠图继续生成。

    kind: account=账号欠费/受限, auth=Key 问题, model=模型不存在/不支持, rate=限流, other=其它
    """

    def __init__(self, message: str, fallback_ok: bool = False, kind: str = "other"):
        super().__init__(message)
        self.fallback_ok = fallback_ok
        self.kind = kind


def _classify_error(status: int, body: str, code: str = "") -> ImageGenError:
    """把服务商返回的错误翻译成人话，并标出能不能退回本地生成。"""
    raw = f"{code} {body}".lower()
    if any(k in raw for k in _FALLBACK_HINTS):
        return ImageGenError(
            "百炼账号当前不可用（欠费 / 额度用尽 / 被限制访问）。\n"
            "去 bailian.console.aliyun.com 查看账号状态、充值或换一个 Key 后再用「AI 精修」。\n"
            "这次先用本地抠图继续生成。",
            fallback_ok=True, kind="account",
        )
    if status == 401 or "invalid api-key" in raw or "invalidapikey" in raw:
        return ImageGenError("API Key 无效或已过期，换一个新的 Key 再试。", kind="auth")
    if status == 429 or "rate limit" in raw or "throttl" in raw:
        return ImageGenError("请求太频繁被限流了，等一分钟再试，或把动作帧数量调少一点。", kind="rate")
    if status == 404 or "not support" in raw or "invalid model" in raw or "model not found" in raw:
        return ImageGenError(
            f"接口或模型不支持（HTTP {status}）。检查「图像模型」是否填对，"
            "百炼要用 qwen-image-2.1-turbo / qwen-image-3.0 这类支持生图的模型。",
            kind="model",
        )
    return ImageGenError(f"图像生成失败（HTTP {status}）：{(code or body or '无返回内容')[:200]}")



def _data_url(path: str) -> str:
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    return f"data:image/png;base64,{b64}"


def _image_key(cfg) -> str:
    return getattr(cfg, "image_api_key", "") or cfg.api_key


def _post_json(url, headers, payload, timeout):
    """发 POST 并解析 JSON，失败时给出可读的错误提示。"""
    try:
        r = requests.post(url, headers=headers, json=payload, timeout=timeout)
    except requests.RequestException as e:
        raise ValueError(f"网络请求失败：{e}")

    if r.status_code != 200:
        body = r.text[:200]
        raise ValueError(
            f"API 返回错误（HTTP {r.status_code}）：{body or '无响应内容'}\n"
            f"请检查 Base URL 是否正确、API Key 是否有效、模型名是否支持。"
        )

    try:
        return r.json()
    except (json.JSONDecodeError, ValueError):
        snippet = (r.text or "").strip()[:200]
        raise ValueError(
            f"API 返回的不是有效 JSON（可能是端点不支持或返回了错误页）：\n{snippet}\n"
            f"提示：图像生成需要服务商支持对应的图像接口，且「图像模型」名要填对。"
        )


def _dashscope_generate(cfg, prompt: str, ref_path: str = None,
                        model: str = "") -> bytes:
    """百炼原生接口生成一张图（可带参考图）。返回 PNG 字节。"""
    content = []
    if ref_path:
        content.append({"image": _data_url(ref_path)})
    content.append({"text": prompt})

    payload = {
        "model": model or getattr(cfg, "image_model", "") or "qwen-image-2.1-turbo",
        "input": {"messages": [{"role": "user", "content": content}]},
    }
    headers = {
        "Authorization": f"Bearer {_image_key(cfg)}",
        "Content-Type": "application/json",
    }

    try:
        r = requests.post(_dashscope_url(cfg), headers=headers, json=payload, timeout=300)
    except requests.RequestException as e:
        raise ValueError(f"网络请求失败：{e}")

    if r.status_code != 200:
        msg = r.text[:300]
        code = ""
        try:
            obj = r.json()
            code = obj.get("code") or ""
            msg = obj.get("message") or msg
        except Exception:
            pass
        raise _classify_error(r.status_code, msg, code)

    data = r.json()
    choices = data.get("output", {}).get("choices", [])
    if not choices:
        raise ValueError("图像生成没有返回结果：" + json.dumps(data, ensure_ascii=False)[:300])

    parts = choices[0].get("message", {}).get("content", [])
    url, b64 = "", ""
    for p in parts:
        if p.get("image"):
            url = p["image"]
        if p.get("b64_json"):
            b64 = p["b64_json"]

    if b64:
        return base64.b64decode(b64)
    if not url:
        raise ValueError("图像生成没有返回图片数据")
    img = requests.get(url, timeout=180)
    img.raise_for_status()
    return img.content


def _openai_generate(cfg, prompt: str) -> bytes:
    """OpenAI 兼容 /images/generations 生成一张图。"""
    url = cfg.base_url.rstrip("/") + "/images/generations"
    headers = {
        "Authorization": f"Bearer {_image_key(cfg)}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": getattr(cfg, "image_model", ""),
        "prompt": prompt,
        "n": 1,
        "size": "1024x1024",
        "response_format": "b64_json",
    }
    data = _post_json(url, headers, payload, 180)
    item = data.get("data", [{}])[0] if data.get("data") else {}
    if item.get("b64_json"):
        return base64.b64decode(item["b64_json"])
    if item.get("url"):
        img = requests.get(item["url"], timeout=180)
        img.raise_for_status()
        return img.content
    raise ValueError("图像生成失败：无返回数据")


# 百炼里能带参考图、又便宜的图像模型（按价格从低到高）
IMAGE_FALLBACK_MODELS = ["qwen-image-2.1-turbo", "qwen-image-3.0", "qwen-image-2.0"]


def _generate(cfg, prompt: str, ref_path: str = None) -> bytes:
    """生成一张图。百炼下若模型没权限，自动按价格顺序换可用模型再试。"""
    api = getattr(cfg, "image_api", "openai")
    if api != "dashscope":
        return _openai_generate(cfg, prompt)

    main_model = getattr(cfg, "image_model", "") or IMAGE_FALLBACK_MODELS[0]
    chain = [main_model] + [m for m in IMAGE_FALLBACK_MODELS if m != main_model]
    tried = []
    for model in chain:
        try:
            return _dashscope_generate(cfg, prompt, ref_path, model=model)
        except ImageGenError as e:
            if getattr(e, "kind", "") != "model":
                raise
            tried.append(model)
    raise ImageGenError(
        "这些图像模型当前账号都用不了：" + "、".join(tried) +
        "。检查「图像模型」名字，或确认账号已开通该模型。"
    )


def restyle_3d(cfg, src_path: str) -> bytes:
    """把上传的形象重绘成 3D 立体形象（同一角色，只换渲染方式）。

    cfg.restyle_style: faithful=忠实原图（默认，脸和头发变化最小），cartoon=更卡通的 3D 风。
    """
    style = getattr(cfg, "restyle_style", "faithful") or "faithful"
    prompt = CARTOON_3D_PROMPT if style == "cartoon" else FAITHFUL_3D_PROMPT
    return _generate(cfg, prompt, ref_path=src_path)


def _action_prompt(action: str, i: int, total: int) -> str:
    phase = ACTION_PHASES[min(i, len(ACTION_PHASES) - 1)] if total <= 4 \
        else ACTION_PHASES[i % len(ACTION_PHASES)]
    return (
        f"画面中的角色保持完全相同的长相、配色、发型和服饰，"
        f"做出「{action}」动作的第 {i + 1}/{total} 帧（{phase}）。"
        "3D 卡通渲染风格，立体光影和自投影；纯白色背景；全身入镜，"
        "同一视角、同一画幅比例，方便逐帧连成动画。"
    )


def generate_action_frames(cfg, action: str, n_frames: int = 4,
                           ref_path: str = None) -> list:
    """生成同一角色做某动作的 n 帧图，返回 [bytes, ...]（每帧 PNG 字节）。"""
    frames = []
    for i in range(n_frames):
        frames.append(
            _generate(cfg, _action_prompt(action, i, n_frames), ref_path=ref_path)
        )
    if len(frames) < n_frames:
        raise ValueError(f"图像生成失败：仅生成 {len(frames)}/{n_frames} 帧")
    return frames


def generate_single(cfg, prompt: str, ref_path: str = None) -> bytes:
    """生成单张图。返回 PNG 字节。"""
    return _generate(cfg, prompt, ref_path=ref_path)
