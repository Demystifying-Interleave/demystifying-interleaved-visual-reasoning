def _vlmeval_stub_factory(name):
    class _VLMEvalMissing:
        _missing_name = name
        def __init__(self, *a, **k):
            raise ImportError(
                f"vlmeval.{name} could not be imported in this environment "
                f"(see set VLMEVAL_DEBUG_IMPORTS=1 for details)."
            )
        def __call__(self, *a, **k):
            raise ImportError(
                f"vlmeval.{name} could not be imported in this environment "
                f"(see set VLMEVAL_DEBUG_IMPORTS=1 for details)."
            )
    return _VLMEvalMissing

try:
    from .gpt import OpenAIWrapper, GPT4V
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .gpt: {_e!r}')
    OpenAIWrapper = _vlmeval_stub_factory('OpenAIWrapper')
    GPT4V = _vlmeval_stub_factory('GPT4V')
try:
    from .hf_chat_model import HFChatModel
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .hf_chat_model: {_e!r}')
    HFChatModel = _vlmeval_stub_factory('HFChatModel')
try:
    from .gemini import GeminiWrapper, Gemini
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .gemini: {_e!r}')
    GeminiWrapper = _vlmeval_stub_factory('GeminiWrapper')
    Gemini = _vlmeval_stub_factory('Gemini')
try:
    from .qwen_vl_api import QwenVLWrapper, QwenVLAPI, Qwen2VLAPI
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .qwen_vl_api: {_e!r}')
    QwenVLWrapper = _vlmeval_stub_factory('QwenVLWrapper')
    QwenVLAPI = _vlmeval_stub_factory('QwenVLAPI')
    Qwen2VLAPI = _vlmeval_stub_factory('Qwen2VLAPI')
try:
    from .qwen_api import QwenAPI
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .qwen_api: {_e!r}')
    QwenAPI = _vlmeval_stub_factory('QwenAPI')
try:
    from .claude import Claude_Wrapper, Claude3V
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .claude: {_e!r}')
    Claude_Wrapper = _vlmeval_stub_factory('Claude_Wrapper')
    Claude3V = _vlmeval_stub_factory('Claude3V')
try:
    from .reka import Reka
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .reka: {_e!r}')
    Reka = _vlmeval_stub_factory('Reka')
try:
    from .glm_vision import GLMVisionAPI
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .glm_vision: {_e!r}')
    GLMVisionAPI = _vlmeval_stub_factory('GLMVisionAPI')
try:
    from .cloudwalk import CWWrapper
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .cloudwalk: {_e!r}')
    CWWrapper = _vlmeval_stub_factory('CWWrapper')
try:
    from .sensechat_vision import SenseChatVisionAPI
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .sensechat_vision: {_e!r}')
    SenseChatVisionAPI = _vlmeval_stub_factory('SenseChatVisionAPI')
try:
    from .siliconflow import SiliconFlowAPI, TeleMMAPI
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .siliconflow: {_e!r}')
    SiliconFlowAPI = _vlmeval_stub_factory('SiliconFlowAPI')
    TeleMMAPI = _vlmeval_stub_factory('TeleMMAPI')
try:
    from .hunyuan import HunyuanVision
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .hunyuan: {_e!r}')
    HunyuanVision = _vlmeval_stub_factory('HunyuanVision')
try:
    from .bailingmm import bailingMMAPI
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .bailingmm: {_e!r}')
    bailingMMAPI = _vlmeval_stub_factory('bailingMMAPI')
try:
    from .bluelm_api import BlueLMWrapper, BlueLM_API
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .bluelm_api: {_e!r}')
    BlueLMWrapper = _vlmeval_stub_factory('BlueLMWrapper')
    BlueLM_API = _vlmeval_stub_factory('BlueLM_API')
try:
    from .jt_vl_chat import JTVLChatAPI
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .jt_vl_chat: {_e!r}')
    JTVLChatAPI = _vlmeval_stub_factory('JTVLChatAPI')
try:
    from .jt_vl_chat_mini import JTVLChatAPI_Mini, JTVLChatAPI_2B
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .jt_vl_chat_mini: {_e!r}')
    JTVLChatAPI_Mini = _vlmeval_stub_factory('JTVLChatAPI_Mini')
    JTVLChatAPI_2B = _vlmeval_stub_factory('JTVLChatAPI_2B')
try:
    from .video_chat_online_v2 import VideoChatOnlineV2API
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .video_chat_online_v2: {_e!r}')
    VideoChatOnlineV2API = _vlmeval_stub_factory('VideoChatOnlineV2API')
try:
    from .taiyi import TaiyiAPI
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .taiyi: {_e!r}')
    TaiyiAPI = _vlmeval_stub_factory('TaiyiAPI')
try:
    from .lmdeploy import LMDeployAPI
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .lmdeploy: {_e!r}')
    LMDeployAPI = _vlmeval_stub_factory('LMDeployAPI')
try:
    from .arm_thinker import ARM_thinker
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .arm_thinker: {_e!r}')
    ARM_thinker = _vlmeval_stub_factory('ARM_thinker')
try:
    from .taichu import TaichuVLAPI, TaichuVLRAPI
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .taichu: {_e!r}')
    TaichuVLAPI = _vlmeval_stub_factory('TaichuVLAPI')
    TaichuVLRAPI = _vlmeval_stub_factory('TaichuVLRAPI')
try:
    from .doubao_vl_api import DoubaoVL
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .doubao_vl_api: {_e!r}')
    DoubaoVL = _vlmeval_stub_factory('DoubaoVL')
try:
    from .mug_u import MUGUAPI
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .mug_u: {_e!r}')
    MUGUAPI = _vlmeval_stub_factory('MUGUAPI')
try:
    from .kimivl_api import KimiVLAPIWrapper, KimiVLAPI
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .kimivl_api: {_e!r}')
    KimiVLAPIWrapper = _vlmeval_stub_factory('KimiVLAPIWrapper')
    KimiVLAPI = _vlmeval_stub_factory('KimiVLAPI')
try:
    from .rbdashmm_chat3_api import RBdashMMChat3_API, RBdashChat3_5_API
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .rbdashmm_chat3_api: {_e!r}')
    RBdashMMChat3_API = _vlmeval_stub_factory('RBdashMMChat3_API')
    RBdashChat3_5_API = _vlmeval_stub_factory('RBdashChat3_5_API')
try:
    from .rbdashmm_chat3_5_api import RBdashMMChat3_78B_API, RBdashMMChat3_5_38B_API
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .rbdashmm_chat3_5_api: {_e!r}')
    RBdashMMChat3_78B_API = _vlmeval_stub_factory('RBdashMMChat3_78B_API')
    RBdashMMChat3_5_38B_API = _vlmeval_stub_factory('RBdashMMChat3_5_38B_API')

__all__ = [
    'OpenAIWrapper', 'HFChatModel', 'GeminiWrapper', 'GPT4V', 'Gemini',
    'QwenVLWrapper', 'QwenVLAPI', 'QwenAPI', 'Claude3V', 'Claude_Wrapper',
    'Reka', 'GLMVisionAPI', 'CWWrapper', 'SenseChatVisionAPI', 'HunyuanVision',
    'Qwen2VLAPI', 'BlueLMWrapper', 'BlueLM_API', 'JTVLChatAPI', 'JTVLChatAPI_Mini', 'JTVLChatAPI_2B',
    'bailingMMAPI', 'TaiyiAPI', 'TeleMMAPI', 'SiliconFlowAPI', 'LMDeployAPI', 'ARM_thinker',
    'TaichuVLAPI', 'TaichuVLRAPI', 'DoubaoVL', "MUGUAPI", 'KimiVLAPIWrapper', 'KimiVLAPI',
    'RBdashMMChat3_API', 'RBdashChat3_5_API', 'RBdashMMChat3_78B_API', 'RBdashMMChat3_5_38B_API',
    'VideoChatOnlineV2API'
]
