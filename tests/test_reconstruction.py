import torch

from labeless.models.mae import normalize_patches, random_masking
from labeless.models.patch import patchify
from labeless.visualization.reconstruction import MASK_GREY, fill_reconstruction, grey_out_hidden, to_pixels

B, P = 4, 4


def _images() -> torch.Tensor:
    return torch.randn(B, 3, 32, 32, generator=torch.Generator().manual_seed(0))


def _mask() -> torch.Tensor:
    return random_masking(B, 64, 0.75, "cpu", generator=torch.Generator().manual_seed(0))[2]


def test_perfect_prediction_gives_back_the_original_image():
    imgs, mask = _images(), _mask()
    pred = normalize_patches(patchify(imgs, P))[0]  # what a perfect norm-pix model would output

    out = fill_reconstruction(pred, imgs, mask, P, norm_pix=True)

    torch.testing.assert_close(out, imgs, atol=1e-5, rtol=1e-5)
    visible = mask == 0  # visible patches are copied, so they must match bit for bit
    assert torch.equal(patchify(out, P)[visible], patchify(imgs, P)[visible])


def test_to_pixels_inverts_dataset_normalization():
    mean, std = [0.49, 0.48, 0.45], [0.25, 0.24, 0.26]
    pixels = torch.rand(B, 3, 32, 32, generator=torch.Generator().manual_seed(1))
    normalized = (pixels - torch.tensor(mean).view(1, 3, 1, 1)) / torch.tensor(std).view(1, 3, 1, 1)
    torch.testing.assert_close(to_pixels(normalized, mean, std), pixels)


def test_grey_out_hidden_greys_exactly_the_hidden_patches():
    pixels, mask = torch.rand(B, 3, 32, 32), _mask()
    out = patchify(grey_out_hidden(pixels, mask, P), P)  # (B, 64, 48)
    hidden = mask.bool()
    assert (out[hidden] == MASK_GREY).all()
    assert torch.equal(out[~hidden], patchify(pixels, P)[~hidden])
