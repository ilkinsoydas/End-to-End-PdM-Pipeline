import torch
from torch import nn

from n_cmapss.models.tcn_blocks import TemporalBlock


class TemporalAttention(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.score = nn.Conv1d(channels, 1, kernel_size=1, bias=False)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        weights = self.score(features).softmax(dim=-1)
        return (features * weights).sum(dim=-1)


class TCNRegressor(nn.Module):
    def __init__(
        self,
        input_channels: int = 18,
        channels: tuple[int, ...] = (32, 32, 64, 64, 64, 64, 64),
        kernel_size: int = 3,
        dropout: float = 0.2,
        use_temporal_attention: bool = False,
    ) -> None:
        super().__init__()
        
        if not channels:
            raise ValueError("At least one temporal block is required.")
        
        blocks = []
        in_channels = input_channels
        
        for level, out_channels in enumerate(channels):
            blocks.append(
                TemporalBlock(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    dilation=2 ** level,
                    dropout=dropout,
                )
            )
            in_channels = out_channels
            
        self.backbone = nn.Sequential(*blocks)
        self.regressor = nn.Linear(channels[-1], 1)
        self.attention = TemporalAttention(channels[-1]) if use_temporal_attention else None

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.backbone(inputs)
        summary = self.attention(features) if self.attention is not None else features[:, :, -1]
        return self.regressor(summary).squeeze(-1)
