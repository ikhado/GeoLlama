import torch
import torch.nn as nn
from transformers import PreTrainedModel, MllamaConfig
from transformers.models.mllama.modeling_mllama import MllamaVisionEncoderLayer
from typing import Optional, Tuple


class MultispectralEmbeddingAdapter(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        config: MllamaConfig,
        num_attention_heads: int = 8,
        num_layers: int = 1,
        ff_mult: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.num_layers = num_layers

        # ----- gating ----------------------------------------------------- #
        self.gate_proj = nn.Linear(hidden_size, hidden_size)

        # ----- attention -------------------------------------------------- #
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_attention_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(hidden_size)

        # ----- MLP / feed‑forward ---------------------------------------- #
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, ff_mult * hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_mult * hidden_size, hidden_size),
            nn.Dropout(dropout),
        )
        self.ffn_norm = nn.LayerNorm(hidden_size)

        # ----- output projection for the fused token ---------------------- #
        self.out_norm = nn.LayerNorm(hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)

        self.dropout = nn.Dropout(dropout)
        # self._init_weights()

    def _initialize_weights(self) -> None:
        def init_weights(module):
            if isinstance(module, nn.Linear):
                # Initialize linear layers with Xavier initialization
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    module.bias.data.zero_()
            elif isinstance(module, nn.LayerNorm):
                # Initialize layer norm
                module.weight.data.fill_(1.0)
                module.bias.data.zero_()
            elif isinstance(module, nn.MultiheadAttention):
                # Initialize multihead attention with Xavier initialization
                nn.init.xavier_uniform_(module.in_proj_weight)
                if module.in_proj_bias is not None:
                    module.in_proj_bias.data.zero_()
                nn.init.xavier_uniform_(module.out_proj.weight)
                if module.out_proj.bias is not None:
                    module.out_proj.bias.data.zero_()

        # Apply initialization to all submodules
        self.apply(init_weights)

    def _fuse_slice_sequence(
        self,
        token_seq: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Fuse a sequence of tokens using gated attention mechanism.

        Args:
            token_seq: (B, N_img, H) - Batch of token sequences
            key_padding_mask: Optional mask for padding tokens

        Returns:
            torch.Tensor: (B, H) - Fused representation for this patch
        """
        # ❶ gating
        gated = token_seq * torch.sigmoid(self.gate_proj(token_seq))

        # ❷ attention  (residual + norm)
        attn_out, _ = self.attn(
            gated, gated, gated,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        attn_out = self.attn_norm(gated + self.dropout(attn_out))

        # ❸ feed‑forward  (residual + norm)
        ffn_out = self.ffn(attn_out)
        ffn_out = self.ffn_norm(attn_out + ffn_out)

        # ❹ pool first image (or mean/CLS token)
        return ffn_out[:, 0, :]  # (B, H)

    def forward(
        self,
        vision_outputs: torch.Tensor,
        aspect_ratio_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Process multi-spectral vision outputs.

        Args:
            vision_outputs: shape (batch_size, num_images, max_tiles, num_patch, hidden_dim)
            aspect_ratio_mask: shape (batch_size, num_images, max_tiles) or None

        Returns:
            torch.Tensor: shape (batch_size, 1, max_tiles, num_patch, hidden_dim)
        """
        batch_size, num_images, max_tiles, num_patch, hidden_dim = vision_outputs.shape

        # Process each tile and patch position independently
        combined_embeddings = []
        for tile_idx in range(max_tiles):
            tile_embeddings = []
            for patch_idx in range(num_patch):
                # Get embeddings for current tile and patch position across all images
                # (batch_size, num_images, hidden_dim)
                patch_embeddings = vision_outputs[:, :, tile_idx, patch_idx, :]

                # Create attention mask if aspect_ratio_mask is provided
                if aspect_ratio_mask is not None:
                    # Get mask for current tile
                    # (batch_size, num_images)
                    attention_mask = aspect_ratio_mask[:, :, tile_idx]
                    # Convert to transformer's expected format (False for valid positions)
                    attention_mask = attention_mask == 0  # True for invalid positions, False for valid

                    # Skip transformer if all positions are invalid
                    if attention_mask.all():
                        # Use the first image's embedding as default
                        combined = patch_embeddings[:, 0, :]
                        tile_embeddings.append(combined)
                        continue
                else:
                    attention_mask = None

                # Apply transformer to combine image embeddings
                # (batch_size, num_images, hidden_dim)
                # transformed = self.my_transformer(patch_embeddings, src_key_padding_mask=attention_mask)
                #
                # # Take the first position as the combined representation
                # # (batch_size, hidden_dim)
                # combined = transformed[:, 0, :]
                combined = self._fuse_slice_sequence(patch_embeddings, attention_mask)
                tile_embeddings.append(combined)

            # Stack the combined embeddings for current tile
            # (batch_size, num_patch, hidden_dim)
            tile_embeddings = torch.stack(tile_embeddings, dim=1)
            combined_embeddings.append(tile_embeddings)

        # Stack the combined embeddings for all tiles
        # (batch_size, max_tiles, num_patch, hidden_dim)
        combined_embeddings = torch.stack(combined_embeddings, dim=1)

        # Add singleton dimension for num_images=1
        # (batch_size, 1, max_tiles, num_patch, hidden_dim)
        combined_embeddings = combined_embeddings.unsqueeze(1)

        return combined_embeddings
