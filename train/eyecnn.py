"""
The eye-state CNN: a 64x64 grayscale eye crop in, one logit out (positive = closed).

    64x64 -> [conv-BN-ReLU-pool] x4 -> 4x4 -> global average pool -> dropout -> linear -> 1

About 97,000 parameters: trains in minutes on a laptop CPU and every layer is easy to explain.
"""
import torch
import torch.nn as nn


class EyeCNN(nn.Module):
    def __init__(self, width: int = 16, dropout: float = 0.3):
        super().__init__()
        self.config = {"width": width, "dropout": dropout}

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),            # halves the width and height
            )

        w = width
        self.features = nn.Sequential(block(1, w), block(w, 2 * w), block(2 * w, 4 * w), block(4 * w, 8 * w))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(8 * w, 1),
        )

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)    # logits, shape (batch,)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(path: str, model: EyeCNN, threshold: float, meta: dict):
    """Weights plus everything needed to use the model later (architecture and the
    probability threshold above which an eye counts as closed)."""
    torch.save({"state_dict": model.state_dict(), "config": model.config,
                "threshold": float(threshold), "meta": meta}, path)


def load_checkpoint(path: str, device="cpu"):
    """Returns (model in eval mode, threshold, meta)."""
    ckpt = torch.load(path, map_location=device)
    model = EyeCNN(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["threshold"], ckpt["meta"]