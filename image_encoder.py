import math
import numpy as np


class LayerNorm:
    def __init__(self, weight, bias):
        self.weight = weight
        self.bias = bias

    def __call__(self, x):
        """Provided: Normalize each token's features; input/output [B,L,D]."""
        # Step 1: Average the last axis and retain it for broadcasting; [B,L,1].
        mean = x.mean(axis=-1, keepdims=True)

        # Step 2: Subtract the mean from each feature; [B,L,D].
        centered = x - mean

        # Step 3: Average squared deviations to obtain the variance; [B,L,1].
        variance = (centered * centered).mean(axis=-1, keepdims=True)

        # Step 4: Divide by sqrt(variance + 1e-5) to avoid division by zero.
        normalized = centered / np.sqrt(variance + 1e-5)

        # Step 5: Apply the learned scale and bias by broadcasting; [B,L,D].
        return normalized * self.weight + self.bias


class MultiHeadAttention:
    def __init__(self, weights, prefix, heads):
        self.qkv_weight = weights[prefix + '.in_proj_weight']  # [3D,D]
        self.qkv_bias = weights[prefix + '.in_proj_bias']      # [3D]
        self.out_weight = weights[prefix + '.out_proj.weight'] # [D,D]
        self.out_bias = weights[prefix + '.out_proj.bias']
        self.heads = heads
        self.width = self.out_bias.shape[0]
        self.head_dim = self.width // heads                  # 64

    
    def split_heads(self, x):
        """Split [B, L, D] into [B, H, L, head_dim]."""

        # Step 1: Read input dimensions.
        batch_size, seq_len, width = x.shape

        # Check feature dimension.
        if width != self.width:
            raise ValueError(
                f"Expected feature dimension {self.width}, got {width}"
            )

        # Step 2: Split feature dimension into multiple heads.
        # [B, L, D] -> [B, L, H, head_dim]
        x = x.reshape(
            batch_size,
            seq_len,
            self.heads,
            self.head_dim
        )

        # Step 3: Move head axis before sequence axis.
        # [B, L, H, head_dim] -> [B, H, L, head_dim]
        x = x.transpose(0, 2, 1, 3)

        return x


    
    def __call__(self, x, causal=False):
        """Compute multi-head attention; input/output [B,L,D]."""

        # Step 1: Apply combined QKV linear projection.
        # [B,L,D] -> [B,L,3D]
        qkv = x @ self.qkv_weight.T + self.qkv_bias

        # Step 2: Split the last axis into Q, K and V.
        # [B,L,3D] -> three [B,L,D] arrays
        q = qkv[:, :, :self.width]
        k = qkv[:, :, self.width:2 * self.width]
        v = qkv[:, :, 2 * self.width:]

        # Step 3: Split each array into multiple heads.
        # [B,L,D] -> [B,H,L,64]
        q = self.split_heads(q)
        k = self.split_heads(k)
        v = self.split_heads(v)

        # Step 4: Transpose K's last two axes.
        # [B,H,L,64] -> [B,H,64,L]
        k = k.transpose(0, 1, 3, 2)

        # Step 5: Calculate scaled attention scores.
        # [B,H,L,64] @ [B,H,64,L] -> [B,H,L,L]
        scores = (q @ k) / math.sqrt(self.head_dim)

        # Step 6: No padding-key mask is required for this checkpoint.

        # Step 7: Apply causal mask when requested.
        if causal:
            for query in range(x.shape[1]):
                scores[:, :, query, query + 1:] = -1e9

        # Step 8: Subtract row maximum for numerical stability.
        scores = scores - np.max(scores, axis=-1, keepdims=True)

        # Step 9: Exponentiate shifted scores.
        attention = np.exp(scores)

        # Step 10: Normalize to obtain attention probabilities.
        attention = attention / np.sum(
            attention, axis=-1, keepdims=True
        )

        # Step 11: Apply attention probabilities to V.
        # [B,H,L,L] @ [B,H,L,64] -> [B,H,L,64]
        context = attention @ v

        # Step 12: Move token axis before head axis.
        # [B,H,L,64] -> [B,L,H,64]
        context = context.transpose(0, 2, 1, 3)

        # Step 13: Merge all heads.
        # [B,L,H,64] -> [B,L,D]
        batch_size, seq_len = x.shape[:2]
        context = context.reshape(batch_size, seq_len, self.width)

        # Step 14: Apply output linear projection.
        # [B,L,D] -> [B,L,D]
        output = context @ self.out_weight.T + self.out_bias

        return output


class GELU:
    def __call__(self, x):
        """Provided: Exact OpenCLIP GELU using basic loops and standard-library erf."""
        # Step 1: Flatten the array to visit scalar values with a plain Python loop.
        values = x.reshape(-1)
        activated = []

        # Step 2: Evaluate erf(x/sqrt(2)); math.erf is a Python standard-library function.
        divisor = math.sqrt(2.0)
        for value in values:
            activated.append(math.erf(float(value) / divisor))

        # Step 3: Restore the original shape and float32 dtype.
        erf_values = np.array(activated, dtype='float32').reshape(x.shape)

        # Step 4: Apply GELU(x)=0.5*x*(1+erf(x/sqrt(2))), matching the actual weights.
        return 0.5 * x * (1.0 + erf_values)


class TransformerBlock:
    def __init__(self, weights, prefix, heads):
        self.norm1 = LayerNorm(weights[prefix+'.ln_1.weight'],weights[prefix+'.ln_1.bias'])
        self.norm2 = LayerNorm(weights[prefix+'.ln_2.weight'],weights[prefix+'.ln_2.bias'])
        self.attention = MultiHeadAttention(weights,prefix+'.attn',heads)
        self.fc1_weight = weights[prefix+'.mlp.c_fc.weight']  # [4D,D]
        self.fc1_bias = weights[prefix+'.mlp.c_fc.bias']
        self.fc2_weight = weights[prefix+'.mlp.c_proj.weight']  # [D,4D]
        self.fc2_bias = weights[prefix+'.mlp.c_proj.bias']
        self.gelu = GELU()

    
    def __call__(self, x, causal=False):
        """Connect attention, MLP and residual paths; [B,L,D]."""

        # Step 1: Normalize features before attention.
        normalized = self.norm1(x)

        # Step 2: Run multi-head attention.
        attention_output = self.attention(normalized, causal=causal)

        # Step 3: Add the attention output to the original input.
        x = x + attention_output

        # Step 4: Normalize again before the MLP.
        normalized = self.norm2(x)

        # Step 5: First MLP linear projection.
        # [B,L,D] -> [B,L,4D]
        hidden = normalized @ self.fc1_weight.T + self.fc1_bias

        # Step 6: Apply GELU activation.
        hidden = self.gelu(hidden)

        # Step 7: Second MLP linear projection.
        # [B,L,4D] -> [B,L,D]
        mlp_output = hidden @ self.fc2_weight.T + self.fc2_bias

        # Step 8: Add the second residual connection.
        x = x + mlp_output

        return x


class ImageEncoder:
    def __init__(self, weights):
        self.patch_weight = weights['visual.conv1.weight'].reshape(768, 3072) # [768,3072]
        self.cls = weights['visual.class_embedding'].reshape(1, 1, 768)
        self.position = weights['visual.positional_embedding']             # [50,768]
        self.pre_norm = LayerNorm(weights['visual.ln_pre.weight'], weights['visual.ln_pre.bias'])
        self.blocks = []
        for layer in range(12):
            prefix = 'visual.transformer.resblocks.' + str(layer)
            self.blocks.append(TransformerBlock(weights, prefix, 12))
        self.post_norm = LayerNorm(weights['visual.ln_post.weight'], weights['visual.ln_post.bias'])
        self.projection = weights['visual.proj']                           # [768,512]

    
    def patchify(self, images):
        """Split [B, 3, 224, 224] into 49 patches; [B, 49, 3072]."""

        # Step 1: Separate patch-grid axes from pixels.
        # [B, 3, 224, 224] -> [B, 3, 7, 32, 7, 32]
        batch_size = images.shape[0]
        x = images.reshape(batch_size, 3, 7, 32, 7, 32)

        # Step 2: Move patch-grid axes before channel and pixel axes.
        # [B, 3, 7, 32, 7, 32] -> [B, 7, 7, 3, 32, 32]
        x = x.transpose(0, 2, 4, 1, 3, 5)

        # Step 3: Flatten each patch in channel-height-width order.
        # [B, 7, 7, 3, 32, 32] -> [B, 49, 3072]
        patches = x.reshape(batch_size, 49, 3072)

        return patches



    
    def embed(self, images):
        """Build visual tokens and add learned positions; [B,50,768]."""

        # Step 1: Convert images into 49 patch vectors.
        # [B,3,224,224] -> [B,49,3072]
        patches = self.patchify(images)

        # Step 2: Project each patch into 768-dimensional features.
        # [B,49,3072] @ [3072,768] -> [B,49,768]
        patches = patches @ self.patch_weight.T

        # Step 3: Repeat CLS token for every image.
        # [1,1,768] -> [B,1,768]
        cls = np.tile(self.cls, (images.shape[0], 1, 1))

        # Step 4: Prepend CLS token to patch sequence.
        # [B,1,768] + [B,49,768] -> [B,50,768]
        tokens = np.concatenate((cls, patches), axis=1)

        # Step 5: Add learned positional embeddings.
        # [B,50,768] + [50,768] -> [B,50,768]
        tokens = tokens + self.position

        return tokens


    
    def __call__(self, images):
        """Return unit-length image vectors; [B,512]."""

        # Step 1: Build patch/CLS embeddings.
        x = self.embed(images)

        # Step 2: Apply pre-layer normalization.
        x = self.pre_norm(x)

        # Step 3: Run all 12 Transformer blocks.
        for block in self.blocks:
            x = block(x)

        # Step 4: Select CLS token at position zero.
        cls = x[:, 0, :]

        # Step 5: Apply post-layer normalization.
        cls = self.post_norm(cls)

        # Step 6: Project into the shared 512-dimensional space.
        projected = cls @ self.projection

        # Step 7: Calculate L2 vector lengths.
        lengths = np.sqrt(np.sum(projected * projected, axis=-1, keepdims=True))

        # Step 8: Prevent division by zero.
        lengths[lengths < 1e-12] = 1e-12

        # Step 9: Normalize each image feature vector.
        output = projected / lengths

        return output


