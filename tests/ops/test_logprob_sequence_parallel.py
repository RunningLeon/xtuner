"""LogProbContext must shard next-token labels using the SequenceContext layout."""
from unittest.mock import Mock, patch

import pytest
import torch

from xtuner.v1.loss.rl_loss import LogProbConfig


@pytest.mark.parametrize("size", [1, 2, 4])
@pytest.mark.parametrize("length", [7, 132])
def test_logprob_labels_sequence_shards(size: int, length: int) -> None:
    labels = torch.arange(length).reshape(1, -1)
    labels[:, -1] = -100
    shards = []
    for rank in range(size):
        mesh = Mock()
        mesh.size.return_value = size
        with patch("xtuner.v1.data_proto.utils.dist.get_rank", return_value=rank):
            ctx = LogProbConfig().build({"shifted_labels": labels.clone()}, sp_mesh=mesh)
        assert ctx is not None
        shards.append(ctx.loss_kwargs.to("cpu").shifted_labels)
    joined = torch.cat(shards, dim=1)
    assert torch.equal(joined[:, :length], labels)
    assert (joined[:, length:] == -100).all()
    assert len({x.shape for x in shards}) == 1
