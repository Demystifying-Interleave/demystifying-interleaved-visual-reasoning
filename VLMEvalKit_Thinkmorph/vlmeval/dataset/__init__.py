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

import warnings

try:
    from .image_base import img_root_map, ImageBaseDataset
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .image_base: {_e!r}')
    img_root_map = _vlmeval_stub_factory('img_root_map')
    ImageBaseDataset = _vlmeval_stub_factory('ImageBaseDataset')
try:
    from .image_caption import ImageCaptionDataset
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .image_caption: {_e!r}')
    ImageCaptionDataset = _vlmeval_stub_factory('ImageCaptionDataset')
try:
    from .image_yorn import ImageYORNDataset
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .image_yorn: {_e!r}')
    ImageYORNDataset = _vlmeval_stub_factory('ImageYORNDataset')
try:
    from .image_mcq import (
        ImageMCQDataset, MMMUDataset, CustomMCQDataset, MUIRDataset, GMAIMMBenchDataset, MMERealWorld, HRBenchDataset,
        NaturalBenchDataset, WeMath, MMMUProDataset, VMCBenchDataset, MedXpertQA_MM_test, LEGO, VisuLogic, CVBench, TDBench,
        MicroBench, OmniMedVQA, MSEarthMCQ, VLMBlind, SCAM, _3DSRBench, AffordanceDataset, OmniEarthMCQBench, XLRSBench,
        TreeBench, CVQA, TopViewRS
    )
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .image_mcq: {_e!r}')
    ImageMCQDataset = _vlmeval_stub_factory('ImageMCQDataset')
    MMMUDataset = _vlmeval_stub_factory('MMMUDataset')
    CustomMCQDataset = _vlmeval_stub_factory('CustomMCQDataset')
    MUIRDataset = _vlmeval_stub_factory('MUIRDataset')
    GMAIMMBenchDataset = _vlmeval_stub_factory('GMAIMMBenchDataset')
    MMERealWorld = _vlmeval_stub_factory('MMERealWorld')
    HRBenchDataset = _vlmeval_stub_factory('HRBenchDataset')
    NaturalBenchDataset = _vlmeval_stub_factory('NaturalBenchDataset')
    WeMath = _vlmeval_stub_factory('WeMath')
    MMMUProDataset = _vlmeval_stub_factory('MMMUProDataset')
    VMCBenchDataset = _vlmeval_stub_factory('VMCBenchDataset')
    MedXpertQA_MM_test = _vlmeval_stub_factory('MedXpertQA_MM_test')
    LEGO = _vlmeval_stub_factory('LEGO')
    VisuLogic = _vlmeval_stub_factory('VisuLogic')
    CVBench = _vlmeval_stub_factory('CVBench')
    TDBench = _vlmeval_stub_factory('TDBench')
    MicroBench = _vlmeval_stub_factory('MicroBench')
    OmniMedVQA = _vlmeval_stub_factory('OmniMedVQA')
    MSEarthMCQ = _vlmeval_stub_factory('MSEarthMCQ')
    VLMBlind = _vlmeval_stub_factory('VLMBlind')
    SCAM = _vlmeval_stub_factory('SCAM')
    _3DSRBench = _vlmeval_stub_factory('_3DSRBench')
    AffordanceDataset = _vlmeval_stub_factory('AffordanceDataset')
    OmniEarthMCQBench = _vlmeval_stub_factory('OmniEarthMCQBench')
    XLRSBench = _vlmeval_stub_factory('XLRSBench')
    TreeBench = _vlmeval_stub_factory('TreeBench')
    CVQA = _vlmeval_stub_factory('CVQA')
    TopViewRS = _vlmeval_stub_factory('TopViewRS')
try:
    from .image_mt import MMDUDataset
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .image_mt: {_e!r}')
    MMDUDataset = _vlmeval_stub_factory('MMDUDataset')
try:
    from .image_vqa import (
        ImageVQADataset, MathVision, OCRBench, MathVista, LLaVABench, LLaVABench_KO, VGRPBench, MMVet, MTVQADataset,
        TableVQABench, CustomVQADataset, CRPE, MathVerse, OlympiadBench, SeePhys, QSpatial, VizWiz, MMNIAH, LogicVista,
        MME_CoT, MMSci_Captioning, Physics_yale, TDBenchGrounding, WildDocBenchmark, OCR_Reasoning, PhyX, CountBenchQA,
        ZEROBench, Omni3DBench, TallyQA, MMEReasoning, MMVMBench, BMMR, OCRBench_v2, AyaVisionBench, MathCanvas, MMReason, Refocus, VSPOriginalDataset
    )
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .image_vqa: {_e!r}')
    ImageVQADataset = _vlmeval_stub_factory('ImageVQADataset')
    MathVision = _vlmeval_stub_factory('MathVision')
    OCRBench = _vlmeval_stub_factory('OCRBench')
    MathVista = _vlmeval_stub_factory('MathVista')
    LLaVABench = _vlmeval_stub_factory('LLaVABench')
    LLaVABench_KO = _vlmeval_stub_factory('LLaVABench_KO')
    VGRPBench = _vlmeval_stub_factory('VGRPBench')
    MMVet = _vlmeval_stub_factory('MMVet')
    MTVQADataset = _vlmeval_stub_factory('MTVQADataset')
    TableVQABench = _vlmeval_stub_factory('TableVQABench')
    CustomVQADataset = _vlmeval_stub_factory('CustomVQADataset')
    CRPE = _vlmeval_stub_factory('CRPE')
    MathVerse = _vlmeval_stub_factory('MathVerse')
    OlympiadBench = _vlmeval_stub_factory('OlympiadBench')
    SeePhys = _vlmeval_stub_factory('SeePhys')
    QSpatial = _vlmeval_stub_factory('QSpatial')
    VizWiz = _vlmeval_stub_factory('VizWiz')
    MMNIAH = _vlmeval_stub_factory('MMNIAH')
    LogicVista = _vlmeval_stub_factory('LogicVista')
    MME_CoT = _vlmeval_stub_factory('MME_CoT')
    MMSci_Captioning = _vlmeval_stub_factory('MMSci_Captioning')
    Physics_yale = _vlmeval_stub_factory('Physics_yale')
    TDBenchGrounding = _vlmeval_stub_factory('TDBenchGrounding')
    WildDocBenchmark = _vlmeval_stub_factory('WildDocBenchmark')
    OCR_Reasoning = _vlmeval_stub_factory('OCR_Reasoning')
    PhyX = _vlmeval_stub_factory('PhyX')
    CountBenchQA = _vlmeval_stub_factory('CountBenchQA')
    ZEROBench = _vlmeval_stub_factory('ZEROBench')
    Omni3DBench = _vlmeval_stub_factory('Omni3DBench')
    TallyQA = _vlmeval_stub_factory('TallyQA')
    MMEReasoning = _vlmeval_stub_factory('MMEReasoning')
    MMVMBench = _vlmeval_stub_factory('MMVMBench')
    BMMR = _vlmeval_stub_factory('BMMR')
    OCRBench_v2 = _vlmeval_stub_factory('OCRBench_v2')
    AyaVisionBench = _vlmeval_stub_factory('AyaVisionBench')
    MathCanvas = _vlmeval_stub_factory('MathCanvas')
    MMReason = _vlmeval_stub_factory('MMReason')
    Refocus = _vlmeval_stub_factory('Refocus')
    VSPOriginalDataset = _vlmeval_stub_factory('VSPOriginalDataset')

try:
    from .image_ccocr import CCOCRDataset
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .image_ccocr: {_e!r}')
    CCOCRDataset = _vlmeval_stub_factory('CCOCRDataset')
try:
    from .image_shortqa import ImageShortQADataset, PathVQA_VAL, PathVQA_TEST
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .image_shortqa: {_e!r}')
    ImageShortQADataset = _vlmeval_stub_factory('ImageShortQADataset')
    PathVQA_VAL = _vlmeval_stub_factory('PathVQA_VAL')
    PathVQA_TEST = _vlmeval_stub_factory('PathVQA_TEST')
try:
    from .text_mcq import CustomTextMCQDataset, TextMCQDataset
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .text_mcq: {_e!r}')
    CustomTextMCQDataset = _vlmeval_stub_factory('CustomTextMCQDataset')
    TextMCQDataset = _vlmeval_stub_factory('TextMCQDataset')

try:
    from .vcr import VCRDataset
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .vcr: {_e!r}')
    VCRDataset = _vlmeval_stub_factory('VCRDataset')
try:
    from .mmlongbench import MMLongBench
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .mmlongbench: {_e!r}')
    MMLongBench = _vlmeval_stub_factory('MMLongBench')
try:
    from .dude import DUDE
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .dude: {_e!r}')
    DUDE = _vlmeval_stub_factory('DUDE')
try:
    from .slidevqa import SlideVQA
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .slidevqa: {_e!r}')
    SlideVQA = _vlmeval_stub_factory('SlideVQA')
try:
    from .vl_rewardbench import VLRewardBench
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .vl_rewardbench: {_e!r}')
    VLRewardBench = _vlmeval_stub_factory('VLRewardBench')
try:
    from .vlm2bench import VLM2Bench
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .vlm2bench: {_e!r}')
    VLM2Bench = _vlmeval_stub_factory('VLM2Bench')
try:
    from .vlmbias import VLMBias
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .vlmbias: {_e!r}')
    VLMBias = _vlmeval_stub_factory('VLMBias')
try:
    from .spatial457 import Spatial457
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .spatial457: {_e!r}')
    Spatial457 = _vlmeval_stub_factory('Spatial457')
try:
    from .charxiv import CharXiv
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .charxiv: {_e!r}')
    CharXiv = _vlmeval_stub_factory('CharXiv')
try:
    from .chartmuseum import ChartMuseum
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .chartmuseum: {_e!r}')
    ChartMuseum = _vlmeval_stub_factory('ChartMuseum')
try:
    from .chartqapro import ChartQAPro
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .chartqapro: {_e!r}')
    ChartQAPro = _vlmeval_stub_factory('ChartQAPro')
try:
    from .refcoco import RefCOCODataset
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .refcoco: {_e!r}')
    RefCOCODataset = _vlmeval_stub_factory('RefCOCODataset')
try:
    from .simplevqa import SimpleVQA
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .simplevqa: {_e!r}')
    SimpleVQA = _vlmeval_stub_factory('SimpleVQA')

try:
    from .mmbench_video import MMBenchVideo
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .mmbench_video: {_e!r}')
    MMBenchVideo = _vlmeval_stub_factory('MMBenchVideo')
try:
    from .videomme import VideoMME
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .videomme: {_e!r}')
    VideoMME = _vlmeval_stub_factory('VideoMME')
try:
    from .video_holmes import Video_Holmes
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .video_holmes: {_e!r}')
    Video_Holmes = _vlmeval_stub_factory('Video_Holmes')
try:
    from .mvbench import MVBench, MVBench_MP4
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .mvbench: {_e!r}')
    MVBench = _vlmeval_stub_factory('MVBench')
    MVBench_MP4 = _vlmeval_stub_factory('MVBench_MP4')
try:
    from .tamperbench import MVTamperBench
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .tamperbench: {_e!r}')
    MVTamperBench = _vlmeval_stub_factory('MVTamperBench')
try:
    from .miabench import MIABench
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .miabench: {_e!r}')
    MIABench = _vlmeval_stub_factory('MIABench')
try:
    from .mlvu import MLVU, MLVU_MCQ, MLVU_OpenEnded
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .mlvu: {_e!r}')
    MLVU = _vlmeval_stub_factory('MLVU')
    MLVU_MCQ = _vlmeval_stub_factory('MLVU_MCQ')
    MLVU_OpenEnded = _vlmeval_stub_factory('MLVU_OpenEnded')
try:
    from .tempcompass import TempCompass, TempCompass_Captioning, TempCompass_MCQ, TempCompass_YorN
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .tempcompass: {_e!r}')
    TempCompass = _vlmeval_stub_factory('TempCompass')
    TempCompass_Captioning = _vlmeval_stub_factory('TempCompass_Captioning')
    TempCompass_MCQ = _vlmeval_stub_factory('TempCompass_MCQ')
    TempCompass_YorN = _vlmeval_stub_factory('TempCompass_YorN')
try:
    from .longvideobench import LongVideoBench
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .longvideobench: {_e!r}')
    LongVideoBench = _vlmeval_stub_factory('LongVideoBench')
try:
    from .video_concat_dataset import ConcatVideoDataset
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .video_concat_dataset: {_e!r}')
    ConcatVideoDataset = _vlmeval_stub_factory('ConcatVideoDataset')
try:
    from .mmgenbench import MMGenBench
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .mmgenbench: {_e!r}')
    MMGenBench = _vlmeval_stub_factory('MMGenBench')
try:
    from .cgbench import CGBench_MCQ_Grounding_Mini, CGBench_OpenEnded_Mini, CGBench_MCQ_Grounding, CGBench_OpenEnded
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .cgbench: {_e!r}')
    CGBench_MCQ_Grounding_Mini = _vlmeval_stub_factory('CGBench_MCQ_Grounding_Mini')
    CGBench_OpenEnded_Mini = _vlmeval_stub_factory('CGBench_OpenEnded_Mini')
    CGBench_MCQ_Grounding = _vlmeval_stub_factory('CGBench_MCQ_Grounding')
    CGBench_OpenEnded = _vlmeval_stub_factory('CGBench_OpenEnded')
try:
    from .CGAVCounting.cg_av_counting import CGAVCounting
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .CGAVCounting.cg_av_counting: {_e!r}')
    CGAVCounting = _vlmeval_stub_factory('CGAVCounting')
try:
    from .dream import DREAM
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .dream: {_e!r}')
    DREAM = _vlmeval_stub_factory('DREAM')
try:
    from .megabench import MEGABench
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .megabench: {_e!r}')
    MEGABench = _vlmeval_stub_factory('MEGABench')
try:
    from .moviechat1k import MovieChat1k
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .moviechat1k: {_e!r}')
    MovieChat1k = _vlmeval_stub_factory('MovieChat1k')
try:
    from .video_mmlu import Video_MMLU_CAP, Video_MMLU_QA
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .video_mmlu: {_e!r}')
    Video_MMLU_CAP = _vlmeval_stub_factory('Video_MMLU_CAP')
    Video_MMLU_QA = _vlmeval_stub_factory('Video_MMLU_QA')
try:
    from .vdc import VDC
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .vdc: {_e!r}')
    VDC = _vlmeval_stub_factory('VDC')
try:
    from .vcrbench import VCRBench
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .vcrbench: {_e!r}')
    VCRBench = _vlmeval_stub_factory('VCRBench')
try:
    from .gobench import GOBenchDataset
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .gobench: {_e!r}')
    GOBenchDataset = _vlmeval_stub_factory('GOBenchDataset')
try:
    from .sfebench import SFE
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .sfebench: {_e!r}')
    SFE = _vlmeval_stub_factory('SFE')
try:
    from .visfactor import VisFactor
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .visfactor: {_e!r}')
    VisFactor = _vlmeval_stub_factory('VisFactor')
try:
    from .ost_bench import OSTDataset
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .ost_bench: {_e!r}')
    OSTDataset = _vlmeval_stub_factory('OSTDataset')
try:
    from .videommmu import VideoMMMU
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .videommmu: {_e!r}')
    VideoMMMU = _vlmeval_stub_factory('VideoMMMU')
try:
    from .vsibench import VSIBench
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .vsibench: {_e!r}')
    VSIBench = _vlmeval_stub_factory('VSIBench')

try:
    from .EgoExoBench.egoexobench import EgoExoBench_MCQ
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .EgoExoBench.egoexobench: {_e!r}')
    EgoExoBench_MCQ = _vlmeval_stub_factory('EgoExoBench_MCQ')
try:
    from .videott import VideoTT
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .videott: {_e!r}')
    VideoTT = _vlmeval_stub_factory('VideoTT')

try:
    from .worldsense import WorldSense
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .worldsense: {_e!r}')
    WorldSense = _vlmeval_stub_factory('WorldSense')
try:
    from .qbench_video import QBench_Video, QBench_Video_MCQ, QBench_Video_VQA
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .qbench_video: {_e!r}')
    QBench_Video = _vlmeval_stub_factory('QBench_Video')
    QBench_Video_MCQ = _vlmeval_stub_factory('QBench_Video_MCQ')
    QBench_Video_VQA = _vlmeval_stub_factory('QBench_Video_VQA')

try:
    from .cmmmu import CMMMU
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .cmmmu: {_e!r}')
    CMMMU = _vlmeval_stub_factory('CMMMU')
try:
    from .emma import EMMADataset
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .emma: {_e!r}')
    EMMADataset = _vlmeval_stub_factory('EMMADataset')
try:
    from .wildvision import WildVision
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .wildvision: {_e!r}')
    WildVision = _vlmeval_stub_factory('WildVision')
try:
    from .mmmath import MMMath
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .mmmath: {_e!r}')
    MMMath = _vlmeval_stub_factory('MMMath')
try:
    from .dynamath import Dynamath
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .dynamath: {_e!r}')
    Dynamath = _vlmeval_stub_factory('Dynamath')
try:
    from .creation import CreationMMBenchDataset
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .creation: {_e!r}')
    CreationMMBenchDataset = _vlmeval_stub_factory('CreationMMBenchDataset')
try:
    from .mmalignbench import MMAlignBench
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .mmalignbench: {_e!r}')
    MMAlignBench = _vlmeval_stub_factory('MMAlignBench')
try:
    from .mindcubebench import MindCubeBench
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .mindcubebench: {_e!r}')
    MindCubeBench = _vlmeval_stub_factory('MindCubeBench')
try:
    from .mmsibench import MMSIBench
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .mmsibench: {_e!r}')
    MMSIBench = _vlmeval_stub_factory('MMSIBench')
try:
    from .arc_agi import ARCAGIDataset
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .arc_agi: {_e!r}')
    ARCAGIDataset = _vlmeval_stub_factory('ARCAGIDataset')
try:
    from .omnispatialbench import OmniSpatialBench
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .omnispatialbench: {_e!r}')
    OmniSpatialBench = _vlmeval_stub_factory('OmniSpatialBench')
try:
    from .sitebench import SiteBenchImage, SiteBenchVideo
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .sitebench: {_e!r}')
    SiteBenchImage = _vlmeval_stub_factory('SiteBenchImage')
    SiteBenchVideo = _vlmeval_stub_factory('SiteBenchVideo')
try:
    from .spatialvizbench import SpatialVizBench
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .spatialvizbench: {_e!r}')
    SpatialVizBench = _vlmeval_stub_factory('SpatialVizBench')
try:
    from .viewspatialbench import ViewSpatialBench
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .viewspatialbench: {_e!r}')
    ViewSpatialBench = _vlmeval_stub_factory('ViewSpatialBench')
try:
    from .erqabench import ERQABench
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .erqabench: {_e!r}')
    ERQABench = _vlmeval_stub_factory('ERQABench')
try:
    from .official_extra_benches import AllAnglesBench, SuperCLEVRBench, TriBenchDataset
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .official_extra_benches: {_e!r}')
    AllAnglesBench = _vlmeval_stub_factory('AllAnglesBench')
    SuperCLEVRBench = _vlmeval_stub_factory('SuperCLEVRBench')
    TriBenchDataset = _vlmeval_stub_factory('TriBenchDataset')
try:
    from .utils import *
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .utils: {_e!r}')
try:
    from ..smp import *
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] ..smp: {_e!r}')
try:
    from .OmniDocBench.omnidocbench import OmniDocBench
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .OmniDocBench.omnidocbench: {_e!r}')
    OmniDocBench = _vlmeval_stub_factory('OmniDocBench')
try:
    from .moat import MOAT
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .moat: {_e!r}')
    MOAT = _vlmeval_stub_factory('MOAT')
try:
    from .GUI.screenspot import ScreenSpot
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .GUI.screenspot: {_e!r}')
    ScreenSpot = _vlmeval_stub_factory('ScreenSpot')
try:
    from .GUI.screenspot_v2 import ScreenSpotV2
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .GUI.screenspot_v2: {_e!r}')
    ScreenSpotV2 = _vlmeval_stub_factory('ScreenSpotV2')
try:
    from .GUI.screenspot_pro import ScreenSpot_Pro
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .GUI.screenspot_pro: {_e!r}')
    ScreenSpot_Pro = _vlmeval_stub_factory('ScreenSpot_Pro')
try:
    from .mmifeval import MMIFEval
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .mmifeval: {_e!r}')
    MMIFEval = _vlmeval_stub_factory('MMIFEval')
try:
    from .chartmimic import ChartMimic
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .chartmimic: {_e!r}')
    ChartMimic = _vlmeval_stub_factory('ChartMimic')
try:
    from .m4bench import M4Bench
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .m4bench: {_e!r}')
    M4Bench = _vlmeval_stub_factory('M4Bench')
try:
    from .vlrmbench import VLRMBench
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .vlrmbench: {_e!r}')
    VLRMBench = _vlmeval_stub_factory('VLRMBench')
try:
    from .mmhelix import MMHELIX
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .mmhelix: {_e!r}')
    MMHELIX = _vlmeval_stub_factory('MMHELIX')
try:
    from .medqbench_mcq import MedqbenchMCQDataset
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .medqbench_mcq: {_e!r}')
    MedqbenchMCQDataset = _vlmeval_stub_factory('MedqbenchMCQDataset')
try:
    from .medqbench_caption import MedqbenchCaptionDataset
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .medqbench_caption: {_e!r}')
    MedqbenchCaptionDataset = _vlmeval_stub_factory('MedqbenchCaptionDataset')
try:
    from .medqbench_paired_description import MedqbenchPairedDescriptionDataset
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .medqbench_paired_description: {_e!r}')
    MedqbenchPairedDescriptionDataset = _vlmeval_stub_factory('MedqbenchPairedDescriptionDataset')
try:
    from .olmOCRBench.olmocrbench import olmOCRBench
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .olmOCRBench.olmocrbench: {_e!r}')
    olmOCRBench = _vlmeval_stub_factory('olmOCRBench')
try:
    from .oceanocr import OceanOCRBench
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .oceanocr: {_e!r}')
    OceanOCRBench = _vlmeval_stub_factory('OceanOCRBench')
try:
    from .matbench import MATBench
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .matbench: {_e!r}')
    MATBench = _vlmeval_stub_factory('MATBench')
try:
    from .video_dataset_config import *
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .video_dataset_config: {_e!r}')

try:
    from .reasonmap_plus import ReasonMap_Plus
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .reasonmap_plus: {_e!r}')
    ReasonMap_Plus = _vlmeval_stub_factory('ReasonMap_Plus')
try:
    from .hipho import HiPhODataset
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .hipho: {_e!r}')
    HiPhODataset = _vlmeval_stub_factory('HiPhODataset')
try:
    from .gsm8k_v import GSM8KVDataset
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .gsm8k_v: {_e!r}')
    GSM8KVDataset = _vlmeval_stub_factory('GSM8KVDataset')
try:
    from .macbench import MaCBench
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .macbench: {_e!r}')
    MaCBench = _vlmeval_stub_factory('MaCBench')
try:
    from .sarena_mini import SArena_MINI
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .sarena_mini: {_e!r}')
    SArena_MINI = _vlmeval_stub_factory('SArena_MINI')
try:
    from .uni_svg import UniSVG
except Exception as _e:
    import os as _os
    if _os.environ.get('VLMEVAL_DEBUG_IMPORTS'):
        print(f'[vlmeval skip] .uni_svg: {_e!r}')
    UniSVG = _vlmeval_stub_factory('UniSVG')


class ConcatDataset(ImageBaseDataset):
    # This dataset takes multiple dataset names as input and aggregate them into a single dataset.
    # Each single dataset should not have a field named `SUB_DATASET`

    DATASET_SETS = {
        'MMMB': ['MMMB_ar', 'MMMB_cn', 'MMMB_en', 'MMMB_pt', 'MMMB_ru', 'MMMB_tr'],
        'MTL_MMBench_DEV': [
            'MMBench_dev_ar', 'MMBench_dev_cn', 'MMBench_dev_en',
            'MMBench_dev_pt', 'MMBench_dev_ru', 'MMBench_dev_tr'
        ],
        'ScreenSpot_Pro': [
            'ScreenSpot_Pro_Development', 'ScreenSpot_Pro_Creative', 'ScreenSpot_Pro_CAD',
            'ScreenSpot_Pro_Scientific', 'ScreenSpot_Pro_Office', 'ScreenSpot_Pro_OS'
        ],
        'ScreenSpot': ['ScreenSpot_Mobile', 'ScreenSpot_Desktop', 'ScreenSpot_Web'],
        'ScreenSpot_v2': ['ScreenSpot_v2_Mobile', 'ScreenSpot_v2_Desktop', 'ScreenSpot_v2_Web'],
        'M4Bench': ['State_Invariance', 'State_Comparison', 'Spatial_Perception', 'Instance_Comparison', 'Detailed_Difference'],  # noqa: E501
    }

    def __init__(self, dataset):
        datasets = self.DATASET_SETS[dataset]
        self.dataset_map = {}
        # The name of the compliation
        self.dataset_name = dataset
        self.datasets = datasets
        for dname in datasets:
            dataset = build_dataset(dname)
            assert dataset is not None, dataset
            self.dataset_map[dname] = dataset
        TYPES = [x.TYPE for x in self.dataset_map.values()]
        MODALITIES = [x.MODALITY for x in self.dataset_map.values()]
        assert np.all([x == TYPES[0] for x in TYPES]), (datasets, TYPES)
        assert np.all([x == MODALITIES[0] for x in MODALITIES]), (datasets, MODALITIES)
        self.TYPE = TYPES[0]
        self.MODALITY = MODALITIES[0]
        data_all = []
        for dname in datasets:
            data = self.dataset_map[dname].data
            data['SUB_DATASET'] = [dname] * len(data)
            if 'image' in data:
                data_new = localize_df(data, dname, nproc=16)
                data_all.append(data_new)
            else:
                data_all.append(data)

        data = pd.concat(data_all)
        data['original_index'] = data.pop('index')
        data['index'] = np.arange(len(data))
        self.data = data

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        idx = line['original_index']
        dname = line['SUB_DATASET']
        org_data = self.dataset_map[dname].data
        org_line = cp.deepcopy(org_data[org_data['index'] == idx]).iloc[0]
        return self.dataset_map[dname].build_prompt(org_line)

    def dump_image(self, line):
        # Assert all images are pre-dumped
        assert 'image' not in line
        assert 'image_path' in line
        tgt_path = toliststr(line['image_path'])
        return tgt_path

    @classmethod
    def supported_datasets(cls):
        return list(cls.DATASET_SETS)

    def evaluate(self, eval_file, **judge_kwargs):
        # First, split the eval_file by dataset
        data_all = load(eval_file)
        for dname in self.datasets:
            tgt = eval_file.replace(self.dataset_name, dname)
            data_sub = data_all[data_all['SUB_DATASET'] == dname]
            data_sub.pop('index')
            data_sub['index'] = data_sub.pop('original_index')
            data_sub.pop('SUB_DATASET')
            dump(data_sub, tgt)
        # Then, evaluate each dataset separately
        df_all = []
        dict_all = {}
        # One of the vars will be used to aggregate results
        for dname in self.datasets:
            tgt = eval_file.replace(self.dataset_name, dname)
            res = self.dataset_map[dname].evaluate(tgt, **judge_kwargs)
            if isinstance(res, pd.DataFrame):
                res['DATASET'] = [dname] * len(res)
                df_all.append(res)
            elif isinstance(res, dict):
                res = {f'{dname}:{k}': v for k, v in res.items()}
                dict_all.update(res)
            else:
                raise NotImplementedError(f'Unknown result type {type(res)}')

        if len(df_all):
            result = pd.concat(df_all)
            score_file = get_intermediate_file_path(eval_file, '_acc', 'csv')
            dump(result, score_file)
            return result
        else:
            score_file = get_intermediate_file_path(eval_file, '_score', 'json')
            dump(dict_all, score_file)
            return dict_all


# Add new supported dataset class here
IMAGE_DATASET = [
    ImageCaptionDataset, ImageYORNDataset, ImageMCQDataset, ImageVQADataset,
    MathVision, MMMUDataset, OCRBench, MathVista, LLaVABench, LLaVABench_KO, VGRPBench, MMVet,
    MTVQADataset, TableVQABench, MMLongBench, VCRDataset, MMDUDataset, DUDE,
    SlideVQA, MUIRDataset, CCOCRDataset, GMAIMMBenchDataset, MMERealWorld,
    HRBenchDataset, CRPE, MathVerse, NaturalBenchDataset, MIABench,
    OlympiadBench, SeePhys,WildVision, MMMath, QSpatial, Dynamath, GSM8KVDataset, MMGenBench, VizWiz,
    MMNIAH, CMMMU, VLRewardBench, WeMath, LogicVista, MMMUProDataset,
    CreationMMBenchDataset, ImageShortQADataset, MMAlignBench, OmniDocBench,
    VLM2Bench, VMCBenchDataset, EMMADataset, MME_CoT, MOAT, MedXpertQA_MM_test,
    LEGO, MMSci_Captioning, Physics_yale, ScreenSpot_Pro, ScreenSpot,
    ScreenSpotV2, MMIFEval, Spatial457, VisuLogic, CVBench, PathVQA_VAL,
    PathVQA_TEST, TDBench, TDBenchGrounding, MicroBench, CharXiv, OmniMedVQA,
    WildDocBenchmark, MSEarthMCQ, OCR_Reasoning, PhyX, VLMBlind, CountBenchQA,
    ZEROBench, SCAM, Omni3DBench, TallyQA, _3DSRBench, BMMR, AffordanceDataset,
    MMEReasoning, GOBenchDataset, SFE, ChartMimic, MMVMBench, XLRSBench,
    OmniEarthMCQBench, VisFactor, OSTDataset, OCRBench_v2, TreeBench, CVQA, M4Bench,
    AyaVisionBench, TopViewRS, VLMBias, MMHELIX, MedqbenchMCQDataset, MathCanvas, MMReason,
    MedqbenchPairedDescriptionDataset, MedqbenchCaptionDataset, ChartMuseum, ChartQAPro, ReasonMap_Plus,
    olmOCRBench, OceanOCRBench, MATBench, VLRMBench, RefCOCODataset, SimpleVQA, HiPhODataset, MaCBench,
    UniSVG, SArena_MINI, Refocus, VSPOriginalDataset, MindCubeBench, MMSIBench, ARCAGIDataset,
    OmniSpatialBench, SiteBenchImage, SpatialVizBench, ViewSpatialBench, ERQABench,
    AllAnglesBench, SuperCLEVRBench, TriBenchDataset
]

VIDEO_DATASET = [
    MMBenchVideo, VideoMME, MVBench, MVBench_MP4, MVTamperBench,
    LongVideoBench, WorldSense, VDC, MovieChat1k, MEGABench,
    MLVU, MLVU_MCQ, MLVU_OpenEnded,
    TempCompass, TempCompass_MCQ, TempCompass_Captioning, TempCompass_YorN,
    CGBench_MCQ_Grounding_Mini, CGBench_OpenEnded_Mini, CGBench_MCQ_Grounding, CGBench_OpenEnded,
    QBench_Video, QBench_Video_MCQ, QBench_Video_VQA,
    Video_MMLU_CAP, Video_MMLU_QA,
    Video_Holmes, VCRBench, CGAVCounting,
    EgoExoBench_MCQ, DREAM, VideoTT, VideoMMMU, VSIBench, SiteBenchVideo

]

TEXT_DATASET = [
    TextMCQDataset
]

CUSTOM_DATASET = [
    CustomMCQDataset, CustomVQADataset, CustomTextMCQDataset
]

DATASET_COLLECTION = [ConcatDataset, ConcatVideoDataset]

DATASET_CLASSES = IMAGE_DATASET + VIDEO_DATASET + TEXT_DATASET + CUSTOM_DATASET + DATASET_COLLECTION  # noqa: E501
DATASET_ALIASES = {
    'OmniSpatial': 'OmniSpatialBench',
    'SITE': 'SiteBenchImage',
    'SITE-Image': 'SiteBenchImage',
    'SITE-Video': 'SiteBenchVideo_32frame',
    'SpatialViz-Bench': 'SpatialVizBench',
    'ViewSpatial-Bench': 'ViewSpatialBench',
    'All-Angles Bench': 'All_Angles_Bench',
    'All-Angles-Bench': 'All_Angles_Bench',
}


def normalize_dataset_name(dataset_name):
    if dataset_name is None:
        return None
    return DATASET_ALIASES.get(dataset_name, dataset_name)


SUPPORTED_DATASETS = []
for DATASET_CLS in DATASET_CLASSES:
    SUPPORTED_DATASETS.extend(DATASET_CLS.supported_datasets())
SUPPORTED_DATASETS.extend([name for name in DATASET_ALIASES if name not in SUPPORTED_DATASETS])
SUPPORTED_DATASETS.extend([name for name in supported_video_datasets if name not in SUPPORTED_DATASETS])
SUPPORTED_DATASETS = list(dict.fromkeys(SUPPORTED_DATASETS))


def DATASET_TYPE(dataset, *, default: str = 'MCQ') -> str:
    dataset = normalize_dataset_name(dataset)
    if dataset in supported_video_datasets:
        dataset_builder = supported_video_datasets[dataset]
        dataset_cls = getattr(dataset_builder, 'func', dataset_builder)
        if hasattr(dataset_cls, 'TYPE'):
            return dataset_cls.TYPE
        return 'Video-MCQ'
    for cls in DATASET_CLASSES:
        if dataset in cls.supported_datasets():
            if hasattr(cls, 'TYPE'):
                return cls.TYPE
    # Have to add specific routine to handle ConcatDataset
    if dataset in ConcatDataset.DATASET_SETS:
        dataset_list = ConcatDataset.DATASET_SETS[dataset]
        TYPES = [DATASET_TYPE(dname) for dname in dataset_list]
        assert np.all([x == TYPES[0] for x in TYPES]), (dataset_list, TYPES)
        return TYPES[0]

    if 'openended' in dataset.lower():
        return 'VQA'
    warnings.warn(f'Dataset {dataset} is a custom one and not annotated as `openended`, will treat as {default}. ')  # noqa: E501
    return default


def DATASET_MODALITY(dataset, *, default: str = 'IMAGE') -> str:
    dataset = normalize_dataset_name(dataset)
    if dataset is None:
        warnings.warn(f'Dataset is not specified, will treat modality as {default}. ')
        return default
    if dataset in supported_video_datasets:
        return 'VIDEO'
    for cls in DATASET_CLASSES:
        if dataset in cls.supported_datasets():
            if hasattr(cls, 'MODALITY'):
                return cls.MODALITY
    # Have to add specific routine to handle ConcatDataset
    if dataset in ConcatDataset.DATASET_SETS:
        dataset_list = ConcatDataset.DATASET_SETS[dataset]
        MODALITIES = [DATASET_MODALITY(dname) for dname in dataset_list]
        assert np.all([x == MODALITIES[0] for x in MODALITIES]), (dataset_list, MODALITIES)
        return MODALITIES[0]

    if 'VIDEO' in dataset.lower():
        return 'VIDEO'
    elif 'IMAGE' in dataset.lower():
        return 'IMAGE'
    warnings.warn(f'Dataset {dataset} is a custom one, will treat modality as {default}. ')
    return default


def build_dataset(dataset_name, **kwargs):
    dataset_name = normalize_dataset_name(dataset_name)
    if dataset_name in supported_video_datasets:
        return supported_video_datasets[dataset_name](**kwargs)

    for cls in DATASET_CLASSES:
        if dataset_name in cls.supported_datasets():
            return cls(dataset=dataset_name, **kwargs)

    warnings.warn(f'Dataset {dataset_name} is not officially supported. ')
    data_file = osp.join(LMUDataRoot(), f'{dataset_name}.tsv')
    if not osp.exists(data_file):
        warnings.warn(f'Data file {data_file} does not exist. Dataset building failed. ')
        return None

    data = load(data_file)
    if 'question' not in [x.lower() for x in data.columns]:
        warnings.warn(f'Data file {data_file} does not have a `question` column. Dataset building failed. ')
        return None

    if 'A' in data and 'B' in data:
        if 'image' in data or 'image_path' in data:
            warnings.warn(f'Will assume unsupported dataset {dataset_name} as a Custom MCQ dataset. ')
            return CustomMCQDataset(dataset=dataset_name, **kwargs)
        else:
            warnings.warn(f'Will assume unsupported dataset {dataset_name} as a Custom Text MCQ dataset. ')
            return CustomTextMCQDataset(dataset=dataset_name, **kwargs)
    else:
        warnings.warn(f'Will assume unsupported dataset {dataset_name} as a Custom VQA dataset. ')
        return CustomVQADataset(dataset=dataset_name, **kwargs)


def infer_dataset_basename(dataset_name):
    basename = "_".join(dataset_name.split("_")[:-1])
    return basename


__all__ = [
    'build_dataset', 'img_root_map', 'build_judge', 'extract_answer_from_item', 'prefetch_answer', 'DEBUG_MESSAGE'
] + [cls.__name__ for cls in DATASET_CLASSES]
