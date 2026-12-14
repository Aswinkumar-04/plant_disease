
import torch
import torch.nn as nn
import torch.nn.functional as F


class VisualSSMBlock(nn.Module):

    def __init__(self, dim, state_dim=16, expand=2):
        super().__init__()

        self.inner_dim = dim * expand
        self.state_dim = state_dim

        self.norm = nn.LayerNorm(dim)

        self.in_proj = nn.Linear(dim, self.inner_dim * 2)

        self.conv1d = nn.Conv1d(
            self.inner_dim,
            self.inner_dim,
            kernel_size=3,
            padding=2,
            groups=self.inner_dim
        )

        self.dt_proj = nn.Linear(self.inner_dim, self.inner_dim)
        self.bc_proj = nn.Linear(self.inner_dim, state_dim * 2)

        self.A_log = nn.Parameter(
            torch.log(torch.arange(1, state_dim + 1).float())
            .unsqueeze(0).repeat(self.inner_dim, 1)
        )

        self.D = nn.Parameter(torch.ones(self.inner_dim))

        self.out_proj = nn.Linear(self.inner_dim, dim)

    def forward(self, x):

        residual = x
        x = self.norm(x)

        u, z = self.in_proj(x).chunk(2, dim=-1)

        u = self.conv1d(u.transpose(1, 2))[..., :x.size(1)]
        u = F.silu(u.transpose(1, 2))

        dt = F.softplus(self.dt_proj(u))

        B, C = self.bc_proj(u).chunk(2, dim=-1)

        A = -torch.exp(self.A_log)

        batch_size, seq_len, _ = u.shape

        state = torch.zeros(
            batch_size,
            self.inner_dim,
            self.state_dim,
            device=x.device,
            dtype=x.dtype
        )

        outputs = []

        for t in range(seq_len):

            dt_t = dt[:, t, :]
            u_t = u[:, t, :]
            B_t = B[:, t, :]
            C_t = C[:, t, :]

            decay = torch.exp(
                dt_t.unsqueeze(-1) * A.unsqueeze(0)
            )

            update = (
                dt_t.unsqueeze(-1)
                * B_t.unsqueeze(1)
                * u_t.unsqueeze(-1)
            )

            state = decay * state + update

            y = (state * C_t.unsqueeze(1)).sum(dim=-1)
            y = y + self.D * u_t

            outputs.append(y)

        y = torch.stack(outputs, dim=1)

        y = y * torch.sigmoid(z)

        return residual + self.out_proj(y)


class VisionMamba(nn.Module):

    def __init__(
        self,
        image_size=224,
        patch_size=16,
        dim=128,
        depth=2,
        state_dim=16
    ):
        super().__init__()

        self.patch_embedding = nn.Conv2d(
            3,
            dim,
            kernel_size=patch_size,
            stride=patch_size
        )

        self.blocks = nn.ModuleList([
            VisualSSMBlock(dim, state_dim)
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(dim)

    def forward(self, x):

        x = self.patch_embedding(x)

        # Convert image patches into a sequence
        x = x.flatten(2).transpose(1, 2)

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)

        # Global feature representation
        x = x.mean(dim=1)

        return x
