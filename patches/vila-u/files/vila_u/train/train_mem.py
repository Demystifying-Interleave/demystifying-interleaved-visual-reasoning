import contextlib
from unittest import mock
from vila_u.train.train import train
from vila_u.train.transformer_normalize_monkey_patch import patched_normalize


def __len__(self):
    return len(self.batch_sampler)


def __iter__(self):
    return self.batch_sampler.__iter__()

if __name__ == "__main__":
    with (
        mock.patch('transformers.image_processing_utils.normalize', new=patched_normalize),
        mock.patch('accelerate.data_loader.BatchSamplerShard.__len__', new=__len__),
        mock.patch('accelerate.data_loader.BatchSamplerShard.__iter__', new=__iter__),
        # accelerate 0.34 enters model.no_sync() between accumulation boundaries; deepspeed >=0.14 defines it and
        # asserts under ZeRO-2 (ACCUM>1 dies at step 0). DeepSpeed already reduces only at its own boundaries, so
        # restore the old no-op (what accelerate's getattr fallback gave before the method existed).
        mock.patch('deepspeed.runtime.engine.DeepSpeedEngine.no_sync', new=lambda self: contextlib.nullcontext())
        ):
            train()
