import os

from ..utils.logging_utils import get_logger
from ..utils.config_utils import BaseConfig

from .openai_gpt import CacheOpenAI
from .base import BaseLLM   # ✅ 这行必须保留：HippoRAG.py 需要从 hipporag.llm import BaseLLM

logger = get_logger(__name__)


def _get_llm_class(config: BaseConfig):
    # vLLM OpenAI-compatible server (localhost) 常见场景：没有 OPENAI_API_KEY 时给个占位
    if config.llm_base_url is not None and 'localhost' in config.llm_base_url and os.getenv('OPENAI_API_KEY') is None:
        os.environ['OPENAI_API_KEY'] = 'sk-'

    # 只有真正用到时才 import，避免 import hipporag 时把一堆 backend 拉进来
    if config.llm_name.startswith('bedrock'):
        from .bedrock_llm import BedrockLLM
        return BedrockLLM(config)

    if config.llm_name.startswith('Transformers/'):
        from .transformers_llm import TransformersLLM
        return TransformersLLM(config)

    # 默认：OpenAI / OpenAI-compatible (含 vLLM server)
    return CacheOpenAI.from_experiment_config(config)
