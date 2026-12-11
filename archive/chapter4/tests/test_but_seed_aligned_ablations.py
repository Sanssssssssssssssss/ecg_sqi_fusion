import torch
from torch import nn

from src.supplemental_transformer_experiments.chapter4_evidence import revision_but as rb


def test_raw_full_aux_keeps_full_batch_but_encoder_sees_only_channel_zero() -> None:
    class Probe(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.seen: torch.Tensor | None = None

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            self.seen = x
            return {"logits": x.mean((1, 2), keepdim=False).unsqueeze(1)}

    probe = Probe()
    model = rb.RawChannelOnly(probe)
    full_batch = torch.randn(3, 8, 32)
    model(full_batch)

    assert rb._uses_full_auxiliary_loss("raw_full_aux")
    assert full_batch.shape[1] == 8
    assert probe.seen is not None and probe.seen.shape[1] == 1
    assert torch.equal(probe.seen, full_batch[:, :1, :])
