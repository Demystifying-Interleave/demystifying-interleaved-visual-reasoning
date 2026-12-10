"""Run the ThinkMorph paper's own evaluation kit (VLMEvalKit_Thinkmorph @ cddb6a3, unchanged) on the base
BAGEL-7B-MoT, to reproduce the paper's Bagel row (Table 2/3: "Bagel-7B is tested under think mode (*: no-think
mode for tasks where thinking prevents Bagel from generating answers)"). The kit only ships a "thinkmorph" config,
so the Bagel configs below reuse the kit's ThinkMorph wrapper (same loader, prompts, sampling: T=0.3, 4096 think
tokens, batch 8) with the Bagel weights and differ only in the inference mode:

  bagel_think             think=True,  understanding_output=True   kit's VLM_THINK_SYSTEM_PROMPT (ThinkMorph's
                                                                    interleaved prompt), text-only answer
  bagel_think_bagelprompt same, with Bagel's own VLM_THINK_SYSTEM_PROMPT (third_party/Bagel/inferencer.py)
  bagel_nothink           think=False, understanding_output=True   no system prompt, plain answer
  bagel_think_gen         think=True,  understanding_output=False  exactly the "thinkmorph" config (interleaved
                                                                    pipeline, may draw images), Bagel weights

Nothing in the kit is edited: configs are added to supported_VLM at runtime, the extra pure-python deps live in
$KIT_EXTRA (appended to sys.path, so the bagel env's own packages win), and BLINK's md5 check is disabled (the
kit's md5 is stale; it would re-download, and GPU nodes are offline). Usage (torchrun, one rank per GPU):
  KIT=... KIT_EXTRA=... BAGEL_PATH=... python -m torch.distributed.run --nproc_per_node 4 \
      scripts/tm_official_bagel.py --data MMVP ... --model bagel_think --work-dir results/bagel_paper --mode infer
"""
import os
import runpy
import subprocess
import sys
from functools import partial

# One GPU per rank, set BEFORE anything imports torch. The kit's run.py does this itself (CUDA_VISIBLE_DEVICES =
# its slice of the node's GPUs) but only at its own top level; here vlmeval is imported first (to register the
# configs below), CUDA gets initialised during that import, and run.py's later setting is ignored. The model is
# built with WORLD_SIZE hidden, so it takes the non-distributed path (accelerate auto device map, GPU 0 first) and
# every rank put its full copy on physical GPU 0 -> 4 x 35 GB, OOM on all benches (2026-11-28 bp_* jobs).
_CVD = os.environ.get("CUDA_VISIBLE_DEVICES")
_LWS, _LR = int(os.environ.get("LOCAL_WORLD_SIZE", 1)), int(os.environ.get("LOCAL_RANK", 0))
if _LWS > 1:
    _gpus = _CVD.split(",") if _CVD else [str(i) for i in range(len(
        subprocess.run(["nvidia-smi", "--list-gpus"], capture_output=True, text=True).stdout.splitlines()))]
    _per = len(_gpus) // _LWS
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(_gpus[_LR * _per:(_LR + 1) * _per])
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

KIT = os.environ["KIT"]
sys.path.insert(0, KIT)
sys.path.append(os.environ["KIT_EXTRA"])
os.chdir(KIT)

BAGEL_VLM_THINK = ("You should first think about the reasoning process in the mind and then provide the user with the "
                   "answer. \nThe reasoning process is enclosed within <think> </think> tags, i.e. <think> reasoning "
                   "process here </think> answer here")

model_arg = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else ""
if model_arg == "bagel_think_bagelprompt":
    import vlmeval.vlm.thinkmorph.batch_inferencer as bi
    import vlmeval.vlm.thinkmorph.inferencer as inf
    inf.VLM_THINK_SYSTEM_PROMPT = bi.VLM_THINK_SYSTEM_PROMPT = BAGEL_VLM_THINK

import vlmeval.config as C  # noqa: E402
from vlmeval.dataset.image_mcq import ImageMCQDataset  # noqa: E402
from vlmeval.vlm.ThinkMorph import ThinkMorph  # noqa: E402

ImageMCQDataset.DATASET_MD5["BLINK"] = None
if os.environ.get("KIT_NOJUDGE") == "1":  # scoring without an OpenAI key (VSP exact, ChartQA no-GPT extraction)
    import kit_nojudge  # noqa: F401
out = os.path.abspath(os.environ.get("SAVE_DIR", "outputs_bagel"))
common = dict(model_path=os.environ["BAGEL_PATH"], temperature=0.3, max_think_token_n=4096, batch_size=8,
              use_torch_compile=False)
C.supported_VLM.update({
    "bagel_think": partial(ThinkMorph, think=True, understanding_output=True, save_dir=out, **common),
    "bagel_think_bagelprompt": partial(ThinkMorph, think=True, understanding_output=True, save_dir=out, **common),
    "bagel_nothink": partial(ThinkMorph, think=False, understanding_output=True, save_dir=out, **common),
    "bagel_think_gen": partial(ThinkMorph, think=True, understanding_output=False, save_dir=out, **common),
})
if _LWS > 1:
    import torch  # noqa: E402
    print(f"[tm_official_bagel] LOCAL_RANK {_LR}: CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']} "
          f"device_count={torch.cuda.device_count()}", flush=True)
    assert torch.cuda.device_count() == _per, "rank sees the wrong GPUs; all ranks would share one GPU"
    # hand run.py the node's full GPU list again so its own slicing (same result) passes its NGPU >= LWS assert
    if _CVD is None:
        del os.environ["CUDA_VISIBLE_DEVICES"]
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = _CVD
sys.argv = [os.path.join(KIT, "run.py")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
