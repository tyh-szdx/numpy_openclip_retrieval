import numpy as np
from image_encoder import LayerNorm, TransformerBlock


class TextEncoder:
    def __init__(self, weights):
        self.embedding = weights['token_embedding.weight'] # [49408,512]
        self.position = weights['positional_embedding']    # [77,512]
        self.blocks = []
        for layer in range(12):
            prefix = 'transformer.resblocks.' + str(layer)
            self.blocks.append(TransformerBlock(weights, prefix, 8))
        self.post_norm = LayerNorm(weights['ln_final.weight'], weights['ln_final.bias'])
        self.projection = weights['text_projection']       # [512,512]

    def embed(self, tokens):
        """Provided: Look up word vectors and add the learned positions."""
        # Step 1: Gather one 512-feature vector per token; [B,77,512].
        words = self.embedding[tokens]

        # Step 2: Add positions by broadcasting over the batch axis.
        return words + self.position

    
    def __call__(self, tokens):
        """Pool the EOT text token and return unit vectors; [B,512]."""

        # Step 1: Look up word vectors and add positions.
        x = self.embed(tokens)

        # Step 2: Run all 12 Transformer layers with causal attention.
        for block in self.blocks:
            x = block(x, causal=True)

        # Step 3: Apply final LayerNorm.
        x = self.post_norm(x)

        # Step 4: Locate the first EOT=49407 token for each sample.
        eot_indices = []

        for i in range(tokens.shape[0]):
            found = -1

            for j in range(tokens.shape[1]):
                if tokens[i, j] == 49407:
                    found = j
                    break

            if found == -1:
                raise ValueError("EOT token 49407 not found")

            eot_indices.append(found)

        # Step 5: Extract one EOT feature vector per sample.
        pooled = []

        for i in range(tokens.shape[0]):
            pooled.append(x[i, eot_indices[i], :])

        pooled = np.stack(pooled, axis=0)

        # Step 6: Project into the shared 512-dimensional space.
        output = pooled @ self.projection

        # Step 7: Calculate L2 lengths.
        squared = output * output
        lengths = np.sqrt(squared.sum(axis=-1, keepdims=True))

        # Step 8: Prevent division by zero.
        lengths[lengths < 1e-12] = 1e-12

        # Step 9: Normalize output vectors.
        return output / lengths
