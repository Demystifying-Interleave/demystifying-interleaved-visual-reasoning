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

import torch

torch.set_grad_enabled(False)
torch.manual_seed(1234)
try:
    from .aria import Aria
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .aria: {_e!r}')
    Aria = _vlmeval_stub_factory('Aria')
try:
    from .base import BaseModel
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .base: {_e!r}')
    BaseModel = _vlmeval_stub_factory('BaseModel')
try:
    from .hawk_vl import HawkVL
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .hawk_vl: {_e!r}')
    HawkVL = _vlmeval_stub_factory('HawkVL')
try:
    from .thyme import Thyme
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .thyme: {_e!r}')
    Thyme = _vlmeval_stub_factory('Thyme')
try:
    from .cogvlm import CogVlm, GLM4v, GLMThinking
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .cogvlm: {_e!r}')
    CogVlm = _vlmeval_stub_factory('CogVlm')
    GLM4v = _vlmeval_stub_factory('GLM4v')
    GLMThinking = _vlmeval_stub_factory('GLMThinking')
try:
    from .emu import Emu, Emu3_chat, Emu3_gen
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .emu: {_e!r}')
    Emu = _vlmeval_stub_factory('Emu')
    Emu3_chat = _vlmeval_stub_factory('Emu3_chat')
    Emu3_gen = _vlmeval_stub_factory('Emu3_gen')
try:
    from .eagle_x import Eagle
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .eagle_x: {_e!r}')
    Eagle = _vlmeval_stub_factory('Eagle')
try:
    from .granite_vision import GraniteVision3
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .granite_vision: {_e!r}')
    GraniteVision3 = _vlmeval_stub_factory('GraniteVision3')
try:
    from .idefics import IDEFICS, IDEFICS2
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .idefics: {_e!r}')
    IDEFICS = _vlmeval_stub_factory('IDEFICS')
    IDEFICS2 = _vlmeval_stub_factory('IDEFICS2')
try:
    from .instructblip import InstructBLIP
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .instructblip: {_e!r}')
    InstructBLIP = _vlmeval_stub_factory('InstructBLIP')
try:
    from .kosmos import Kosmos2
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .kosmos: {_e!r}')
    Kosmos2 = _vlmeval_stub_factory('Kosmos2')
try:
    from .llava import (
        LLaVA,
        LLaVA_Next,
        LLaVA_XTuner,
        LLaVA_Next2,
        LLaVA_OneVision,
        LLaVA_OneVision_HF,
    )
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .llava: {_e!r}')
    LLaVA = _vlmeval_stub_factory('LLaVA')
    LLaVA_Next = _vlmeval_stub_factory('LLaVA_Next')
    LLaVA_XTuner = _vlmeval_stub_factory('LLaVA_XTuner')
    LLaVA_Next2 = _vlmeval_stub_factory('LLaVA_Next2')
    LLaVA_OneVision = _vlmeval_stub_factory('LLaVA_OneVision')
    LLaVA_OneVision_HF = _vlmeval_stub_factory('LLaVA_OneVision_HF')
try:
    from .vita import VITA, VITAQwen2
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .vita: {_e!r}')
    VITA = _vlmeval_stub_factory('VITA')
    VITAQwen2 = _vlmeval_stub_factory('VITAQwen2')
try:
    from .long_vita import LongVITA
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .long_vita: {_e!r}')
    LongVITA = _vlmeval_stub_factory('LongVITA')
try:
    from .minicpm_v import MiniCPM_V, MiniCPM_Llama3_V, MiniCPM_V_2_6, MiniCPM_o_2_6, MiniCPM_V_4, MiniCPM_V_4_5
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .minicpm_v: {_e!r}')
    MiniCPM_V = _vlmeval_stub_factory('MiniCPM_V')
    MiniCPM_Llama3_V = _vlmeval_stub_factory('MiniCPM_Llama3_V')
    MiniCPM_V_2_6 = _vlmeval_stub_factory('MiniCPM_V_2_6')
    MiniCPM_o_2_6 = _vlmeval_stub_factory('MiniCPM_o_2_6')
    MiniCPM_V_4 = _vlmeval_stub_factory('MiniCPM_V_4')
    MiniCPM_V_4_5 = _vlmeval_stub_factory('MiniCPM_V_4_5')
try:
    from .minigpt4 import MiniGPT4
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .minigpt4: {_e!r}')
    MiniGPT4 = _vlmeval_stub_factory('MiniGPT4')
try:
    from .mmalaya import MMAlaya, MMAlaya2
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .mmalaya: {_e!r}')
    MMAlaya = _vlmeval_stub_factory('MMAlaya')
    MMAlaya2 = _vlmeval_stub_factory('MMAlaya2')
try:
    from .monkey import Monkey, MonkeyChat
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .monkey: {_e!r}')
    Monkey = _vlmeval_stub_factory('Monkey')
    MonkeyChat = _vlmeval_stub_factory('MonkeyChat')
try:
    from .moondream import Moondream1, Moondream2
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .moondream: {_e!r}')
    Moondream1 = _vlmeval_stub_factory('Moondream1')
    Moondream2 = _vlmeval_stub_factory('Moondream2')
try:
    from .minimonkey import MiniMonkey
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .minimonkey: {_e!r}')
    MiniMonkey = _vlmeval_stub_factory('MiniMonkey')
try:
    from .mplug_owl2 import mPLUG_Owl2
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .mplug_owl2: {_e!r}')
    mPLUG_Owl2 = _vlmeval_stub_factory('mPLUG_Owl2')
try:
    from .omnilmm import OmniLMM12B
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .omnilmm: {_e!r}')
    OmniLMM12B = _vlmeval_stub_factory('OmniLMM12B')
try:
    from .open_flamingo import OpenFlamingo
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .open_flamingo: {_e!r}')
    OpenFlamingo = _vlmeval_stub_factory('OpenFlamingo')
try:
    from .pandagpt import PandaGPT
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .pandagpt: {_e!r}')
    PandaGPT = _vlmeval_stub_factory('PandaGPT')
try:
    from .qwen_vl import QwenVL, QwenVLChat
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .qwen_vl: {_e!r}')
    QwenVL = _vlmeval_stub_factory('QwenVL')
    QwenVLChat = _vlmeval_stub_factory('QwenVLChat')
try:
    from .qwen2_vl import Qwen2VLChat, Qwen2VLChatAguvis
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .qwen2_vl: {_e!r}')
    Qwen2VLChat = _vlmeval_stub_factory('Qwen2VLChat')
    Qwen2VLChatAguvis = _vlmeval_stub_factory('Qwen2VLChatAguvis')
try:
    from .qwen3_vl import Qwen3VLChat
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .qwen3_vl: {_e!r}')
    Qwen3VLChat = _vlmeval_stub_factory('Qwen3VLChat')
try:
    from .transcore_m import TransCoreM
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .transcore_m: {_e!r}')
    TransCoreM = _vlmeval_stub_factory('TransCoreM')
try:
    from .visualglm import VisualGLM
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .visualglm: {_e!r}')
    VisualGLM = _vlmeval_stub_factory('VisualGLM')
try:
    from .xcomposer import (
        ShareCaptioner,
        XComposer,
        XComposer2,
        XComposer2_4KHD,
        XComposer2d5,
    )
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .xcomposer: {_e!r}')
    ShareCaptioner = _vlmeval_stub_factory('ShareCaptioner')
    XComposer = _vlmeval_stub_factory('XComposer')
    XComposer2 = _vlmeval_stub_factory('XComposer2')
    XComposer2_4KHD = _vlmeval_stub_factory('XComposer2_4KHD')
    XComposer2d5 = _vlmeval_stub_factory('XComposer2d5')
try:
    from .yi_vl import Yi_VL
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .yi_vl: {_e!r}')
    Yi_VL = _vlmeval_stub_factory('Yi_VL')
try:
    from .internvl import InternVLChat
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .internvl: {_e!r}')
    InternVLChat = _vlmeval_stub_factory('InternVLChat')
try:
    from .interns1 import InternS1Chat
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .interns1: {_e!r}')
    InternS1Chat = _vlmeval_stub_factory('InternS1Chat')
try:
    from .deepseek_vl import DeepSeekVL
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .deepseek_vl: {_e!r}')
    DeepSeekVL = _vlmeval_stub_factory('DeepSeekVL')
try:
    from .deepseek_vl2 import DeepSeekVL2
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .deepseek_vl2: {_e!r}')
    DeepSeekVL2 = _vlmeval_stub_factory('DeepSeekVL2')
try:
    from .janus import Janus
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .janus: {_e!r}')
    Janus = _vlmeval_stub_factory('Janus')
try:
    from .mgm import Mini_Gemini
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .mgm: {_e!r}')
    Mini_Gemini = _vlmeval_stub_factory('Mini_Gemini')
try:
    from .bunnyllama3 import BunnyLLama3
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .bunnyllama3: {_e!r}')
    BunnyLLama3 = _vlmeval_stub_factory('BunnyLLama3')
try:
    from .vxverse import VXVERSE
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .vxverse: {_e!r}')
    VXVERSE = _vlmeval_stub_factory('VXVERSE')
try:
    from .gemma import PaliGemma, Gemma3
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .gemma: {_e!r}')
    PaliGemma = _vlmeval_stub_factory('PaliGemma')
    Gemma3 = _vlmeval_stub_factory('Gemma3')
try:
    from .qh_360vl import QH_360VL
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .qh_360vl: {_e!r}')
    QH_360VL = _vlmeval_stub_factory('QH_360VL')
try:
    from .phi3_vision import Phi3Vision, Phi3_5Vision
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .phi3_vision: {_e!r}')
    Phi3Vision = _vlmeval_stub_factory('Phi3Vision')
    Phi3_5Vision = _vlmeval_stub_factory('Phi3_5Vision')
try:
    from .phi4_multimodal import Phi4Multimodal
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .phi4_multimodal: {_e!r}')
    Phi4Multimodal = _vlmeval_stub_factory('Phi4Multimodal')
try:
    from .wemm import WeMM
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .wemm: {_e!r}')
    WeMM = _vlmeval_stub_factory('WeMM')
try:
    from .cambrian import Cambrian
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .cambrian: {_e!r}')
    Cambrian = _vlmeval_stub_factory('Cambrian')
try:
    from .chameleon import Chameleon
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .chameleon: {_e!r}')
    Chameleon = _vlmeval_stub_factory('Chameleon')
try:
    from .video_llm import (
        VideoLLaVA,
        VideoLLaVA_HF,
        Chatunivi,
        VideoChatGPT,
        LLaMAVID,
        VideoChat2_HD,
        PLLaVA,
    )
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .video_llm: {_e!r}')
    VideoLLaVA = _vlmeval_stub_factory('VideoLLaVA')
    VideoLLaVA_HF = _vlmeval_stub_factory('VideoLLaVA_HF')
    Chatunivi = _vlmeval_stub_factory('Chatunivi')
    VideoChatGPT = _vlmeval_stub_factory('VideoChatGPT')
    LLaMAVID = _vlmeval_stub_factory('LLaMAVID')
    VideoChat2_HD = _vlmeval_stub_factory('VideoChat2_HD')
    PLLaVA = _vlmeval_stub_factory('PLLaVA')
try:
    from .vila import VILA, NVILA
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .vila: {_e!r}')
    VILA = _vlmeval_stub_factory('VILA')
    NVILA = _vlmeval_stub_factory('NVILA')
try:
    from .ovis import Ovis, Ovis1_6, Ovis1_6_Plus, Ovis2, OvisU1, Ovis2_5
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .ovis: {_e!r}')
    Ovis = _vlmeval_stub_factory('Ovis')
    Ovis1_6 = _vlmeval_stub_factory('Ovis1_6')
    Ovis1_6_Plus = _vlmeval_stub_factory('Ovis1_6_Plus')
    Ovis2 = _vlmeval_stub_factory('Ovis2')
    OvisU1 = _vlmeval_stub_factory('OvisU1')
    Ovis2_5 = _vlmeval_stub_factory('Ovis2_5')
try:
    from .mantis import Mantis
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .mantis: {_e!r}')
    Mantis = _vlmeval_stub_factory('Mantis')
try:
    from .mixsense import LLama3Mixsense
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .mixsense: {_e!r}')
    LLama3Mixsense = _vlmeval_stub_factory('LLama3Mixsense')
try:
    from .parrot import Parrot
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .parrot: {_e!r}')
    Parrot = _vlmeval_stub_factory('Parrot')
try:
    from .omchat import OmChat
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .omchat: {_e!r}')
    OmChat = _vlmeval_stub_factory('OmChat')
try:
    from .rbdash import RBDash
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .rbdash: {_e!r}')
    RBDash = _vlmeval_stub_factory('RBDash')
try:
    from .xgen_mm import XGenMM
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .xgen_mm: {_e!r}')
    XGenMM = _vlmeval_stub_factory('XGenMM')
try:
    from .slime import SliME
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .slime: {_e!r}')
    SliME = _vlmeval_stub_factory('SliME')
try:
    from .mplug_owl3 import mPLUG_Owl3
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .mplug_owl3: {_e!r}')
    mPLUG_Owl3 = _vlmeval_stub_factory('mPLUG_Owl3')
try:
    from .pixtral import Pixtral
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .pixtral: {_e!r}')
    Pixtral = _vlmeval_stub_factory('Pixtral')
try:
    from .llama_vision import llama_vision
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .llama_vision: {_e!r}')
    llama_vision = _vlmeval_stub_factory('llama_vision')
try:
    from .llama4 import llama4
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .llama4: {_e!r}')
    llama4 = _vlmeval_stub_factory('llama4')
try:
    from .molmo import molmo
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .molmo: {_e!r}')
    molmo = _vlmeval_stub_factory('molmo')
try:
    from .points import POINTS, POINTSV15
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .points: {_e!r}')
    POINTS = _vlmeval_stub_factory('POINTS')
    POINTSV15 = _vlmeval_stub_factory('POINTSV15')
try:
    from .nvlm import NVLM
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .nvlm: {_e!r}')
    NVLM = _vlmeval_stub_factory('NVLM')
try:
    from .vintern_chat import VinternChat
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .vintern_chat: {_e!r}')
    VinternChat = _vlmeval_stub_factory('VinternChat')
try:
    from .h2ovl_mississippi import H2OVLChat
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .h2ovl_mississippi: {_e!r}')
    H2OVLChat = _vlmeval_stub_factory('H2OVLChat')
try:
    from .falcon_vlm import Falcon2VLM
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .falcon_vlm: {_e!r}')
    Falcon2VLM = _vlmeval_stub_factory('Falcon2VLM')
try:
    from .smolvlm import SmolVLM, SmolVLM2
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .smolvlm: {_e!r}')
    SmolVLM = _vlmeval_stub_factory('SmolVLM')
    SmolVLM2 = _vlmeval_stub_factory('SmolVLM2')
try:
    from .sail_vl import SailVL
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .sail_vl: {_e!r}')
    SailVL = _vlmeval_stub_factory('SailVL')
try:
    from .valley import Valley2Chat, Valley3Chat
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .valley: {_e!r}')
    Valley2Chat = _vlmeval_stub_factory('Valley2Chat')
    Valley3Chat = _vlmeval_stub_factory('Valley3Chat')
try:
    from .ross import Ross
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .ross: {_e!r}')
    Ross = _vlmeval_stub_factory('Ross')
try:
    from .ola import Ola
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .ola: {_e!r}')
    Ola = _vlmeval_stub_factory('Ola')
try:
    from .x_vl import X_VL_HF
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .x_vl: {_e!r}')
    X_VL_HF = _vlmeval_stub_factory('X_VL_HF')
try:
    from .ursa import UrsaChat
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .ursa: {_e!r}')
    UrsaChat = _vlmeval_stub_factory('UrsaChat')
try:
    from .vlm_r1 import VLMR1Chat
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .vlm_r1: {_e!r}')
    VLMR1Chat = _vlmeval_stub_factory('VLMR1Chat')
try:
    from .aki import AKI
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .aki: {_e!r}')
    AKI = _vlmeval_stub_factory('AKI')
try:
    from .ristretto import Ristretto
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .ristretto: {_e!r}')
    Ristretto = _vlmeval_stub_factory('Ristretto')
try:
    from .vlaa_thinker import VLAAThinkerChat
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .vlaa_thinker: {_e!r}')
    VLAAThinkerChat = _vlmeval_stub_factory('VLAAThinkerChat')
try:
    from .kimi_vl import KimiVL
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .kimi_vl: {_e!r}')
    KimiVL = _vlmeval_stub_factory('KimiVL')
try:
    from .wethink_vl import WeThinkVL
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .wethink_vl: {_e!r}')
    WeThinkVL = _vlmeval_stub_factory('WeThinkVL')
try:
    from .flash_vl import FlashVL
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .flash_vl: {_e!r}')
    FlashVL = _vlmeval_stub_factory('FlashVL')
try:
    from .oryx import Oryx
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .oryx: {_e!r}')
    Oryx = _vlmeval_stub_factory('Oryx')
try:
    from .treevgr import TreeVGR
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .treevgr: {_e!r}')
    TreeVGR = _vlmeval_stub_factory('TreeVGR')
try:
    from .varco_vision import VarcoVision
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .varco_vision: {_e!r}')
    VarcoVision = _vlmeval_stub_factory('VarcoVision')
try:
    from .qtunevl import (
        QTuneVL,
        QTuneVLChat,
    )
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .qtunevl: {_e!r}')
    QTuneVL = _vlmeval_stub_factory('QTuneVL')
    QTuneVLChat = _vlmeval_stub_factory('QTuneVLChat')
try:
    from .keye_vlm import KeyeChat
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .keye_vlm: {_e!r}')
    KeyeChat = _vlmeval_stub_factory('KeyeChat')
try:
    from .qianfan_vl import Qianfan_VL
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .qianfan_vl: {_e!r}')
    Qianfan_VL = _vlmeval_stub_factory('Qianfan_VL')
try:
    from .logics import Logics_Thinking
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .logics: {_e!r}')
    Logics_Thinking = _vlmeval_stub_factory('Logics_Thinking')
# from .cosmos import Cosmos
try:
    from .liquid import LFM2VL
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .liquid: {_e!r}')
    LFM2VL = _vlmeval_stub_factory('LFM2VL')
try:
    from .insight_v import InsightV
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .insight_v: {_e!r}')
    InsightV = _vlmeval_stub_factory('InsightV')

try:
    from .ThinkMorph import ThinkMorph
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .ThinkMorph: {_e!r}')
    ThinkMorph = _vlmeval_stub_factory('ThinkMorph')
