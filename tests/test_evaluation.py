import torch
from torch import nn

from labeless.evaluation.accuracy import evaluate


class AlwaysClassZero(nn.Module):
    def forward(self, x):
        logits = torch.zeros(len(x), 10)
        logits[:, 0] = 1
        return logits


def _batch(labels):
    return torch.zeros(len(labels), 3, 32, 32), torch.tensor(labels)


def test_evaluate_counts_over_all_images():
    # Uneven batches: averaging per-batch accuracies would give 0.5, not 4/6.
    loader = [_batch([0, 0, 0, 0]), _batch([1, 1])]

    assert evaluate(AlwaysClassZero(), loader, "cpu") == 4 / 6


def test_evaluate_switches_model_to_eval_mode():
    model = AlwaysClassZero().train()

    evaluate(model, [_batch([0])], "cpu")

    assert not model.training
