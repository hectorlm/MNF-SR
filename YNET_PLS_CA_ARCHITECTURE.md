# CrossAttentiveYNet Architecture Documentation

## Quick Reference

### Model Overview
```
Input Streams:
  ┌─────────────────────────────────────┐
  │  y_lr (1 channel, low-res)          │  ──→ Encoder_Y ───────────────┐
  │  Example: T1ρ 128×128              │                              │
  └─────────────────────────────────────┘                              │
                                                                        ├──→ Decoder ──→ y_hat_HR
  ┌─────────────────────────────────────┐                              │   (High-res
  │  x_hr (3 channels, high-res)        │  ──→ Encoder_X ───────────────│    target)
  │  Example: PD, T1, T2 (256×256)      │                              │
  └─────────────────────────────────────┘                              │
                                                                        │
Training Only:                                                          │
  ┌─────────────────────────────────────┐                              │
  │  y_hr_gt (1 channel, ground truth)  │  ──→ Encoder_Y_GT ──────────┘
  │  Example: T1ρ 256×256              │      (for PLS loss only)
  └─────────────────────────────────────┘
```

## Component Relationships

### Data Flow Through the Model

1. **Encoding Phase**
   ```
   Encoder_Y(y_lr):
     - Input: (B, 1, H_lr, W_lr)
     - Processing: ConvBlock → AvgPool2d → ConvBlock → AvgPool2d → ConvBlock
     - Outputs:
         * y_skip_features: [(B, C1, H1, W1), (B, C2, H2, W2), (B, C3, H3, W3)]
         * z_Y: (B, C3, H3, W3) - bottleneck features
   
   Encoder_X(x_hr):
     - Input: (B, 3, H_hr, W_hr)
     - Processing: Identical architecture to Encoder_Y
     - Outputs:
         * x_skip_features: [(B, C1, H1, W1), (B, C2, H2, W2), (B, C3, H3, W3)]
         * z_X: (B, C3, H3, W3) - bottleneck features
   
   Encoder_Y_GT(y_hr_gt): [Training only]
     - Input: (B, 1, H_hr, W_hr)
     - Processing: Same as Encoder_Y
     - Output: z_Y_GT: (B, C3, H3, W3)
   ```

2. **Bottleneck Fusion**
   ```
   Concatenate: torch.cat([z_Y, z_X], dim=1)
   Result: (B, 2*C3, H3, W3)
   Process: ConvBlock(2*C3 → C3)
   ```

3. **Decoding Phase with Cross-Attention**
   ```
   For each decoder level i (from bottom to top):
   
     a) Extract skip features from both encoders:
        - skip_Y_i = y_skip_features[-(i+1)]
        - skip_X_i = x_skip_features[-(i+1)]
     
     b) Apply Cross-Attention Fusion:
        attended_X_i = CrossAttentionModule[i](skip_Y_i, skip_X_i)
        
        Inside CrossAttentionModule:
        - Q = Conv1x1(skip_Y_i) → (B, embed_dim, H, W)
        - K = Conv1x1(skip_X_i) → (B, embed_dim, H, W)
        - V = Conv1x1(skip_X_i) → (B, embed_dim, H, W)
        - Attention(Q, K, V) = softmax(Q·K^T/√d_k)·V
        - Output = Conv1x1(Attention) → (B, C, H, W)
     
     c) Upsample from decoder:
        upsampled_i = TransposeConvBlock(decoder_output)
     
     d) Skip connection concatenation:
        merged_i = cat([upsampled_i, skip_Y_i, attended_X_i], dim=1)
     
     e) Feature refinement:
        decoder_output = ConvBlock(merged_i)
   
   Output shape progression:
   - Start: (B, C_bottleneck, H_small, W_small)
   - Level 1: (B, C/2, H_small*2, W_small*2)
   - Level 2: (B, C/4, H_small*4, W_small*4)
   - ...
   - Final: (B, C_base, H_lr, W_lr)
   ```

4. **Final Output Generation**
   ```
   - Upsample once more: (B, C_base, H_hr, W_hr)
   - Concatenate with initial skip features from both encoders
   - Final convolution: 1×1 conv → (B, 1, H_hr, W_hr)
   - Sigmoid activation → y_hat_HR in [0, 1]
   ```

## Loss Function Components

### Loss Architecture

```
          Model Forward Pass
                 │
    ┌────────────┼────────────┐
    ▼            ▼            ▼
 y_hat_HR      z_X        z_Y_GT
    │            │            │
    │   ┌────────┘            │
    │   │                     │
    ▼   ▼                     ▼
  L1Loss()              CosineSimilarity()
  (pixel-wise)          or MSELoss()
    │                     (latent space)
    ├─ L_Recon            │
    │  (λ₁=1.0)          ├─ L_PLS
    │                    │  (λ₂=0.1)
    │   ┌────────────────┘
    │   │
    │   │ ┌──────────────────────┐
    │   │ │ VGG Feature Extraction│
    │   │ └──────────────────────┘
    │   │         │
    │   │         ▼
    │   │      L1Loss()
    │   │      (feature space)
    │   │         │
    │   │         ├─ L_Perceptual
    │   │         │  (λ₃=0.01)
    │   │
    └───┴─────────────┬──────────┘
                      ▼
            L_total = λ₁·L_Recon
                    + λ₂·L_PLS
                    + λ₃·L_Perceptual
```

## Cross-Attention Mechanism Details

### Multi-Head Cross-Attention

```
Input: f_Y (from Encoder_Y skip), f_X (from Encoder_X skip)

Step 1: Project to Q, K, V
┌─────────┐         ┌───────────────┐         ┌────────────┐
│  f_Y    │         │  f_X          │         │  f_X       │
│(B,C,H,W)│         │ (B,C,H,W)     │         │ (B,C,H,W)  │
└────┬────┘         └───────┬───────┘         └────┬───────┘
     │ Conv1x1              │ Conv1x1             │ Conv1x1
     ▼                      ▼                     ▼
  Q(B,D,H,W)            K(B,D,H,W)           V(B,D,H,W)

Step 2: Reshape for multi-head attention
Reshape to (B, num_heads, H*W, head_dim)

Step 3: Compute scaled dot-product attention per head
For each head h:
  scores_h = Q_h @ K_h^T / √d_k  →  (B, H*W, H*W)
  weights_h = softmax(scores_h)
  output_h = weights_h @ V_h      →  (B, H*W, d_k)

Step 4: Concatenate heads and project output
concat([output_1, ..., output_num_heads]) → (B, D, H, W)
output = Conv1x1(concat)                  → (B, C, H, W)

Output: Attended features where X is modulated by Y's query pattern
```

### Intuition Behind Cross-Attention

The cross-attention module intelligently selects information from the high-resolution guide images (X_HR) based on what the low-resolution target image (Y_LR) "queries" for:

- **Query (Q)**: "What information does Y_LR need?"
- **Key (K)**: "What information does X_HR offer?"
- **Value (V)**: "How much of X_HR's information should be attended to?"

The attention weights determine which spatial locations and features from X_HR are most relevant to the corresponding query patterns from Y_LR.

## Channel Evolution Through Network

Example with chans=32, num_pool_layers=2:

```
Forward Pass (Encoding):
─────────────────────────
Input: y_lr (1 channel)        Input: x_hr (3 channels)
       ↓                              ↓
Encoder_Y[0]: Conv (1→32)    Encoder_X[0]: Conv (3→32)
Output: (B, 32, H, W)        Output: (B, 32, H, W)
       ↓                              ↓
MaxPool2d(2)                 MaxPool2d(2)
       ↓                              ↓
Encoder_Y[1]: Conv (32→64)   Encoder_X[1]: Conv (32→64)
Output: (B, 64, H/2, W/2)    Output: (B, 64, H/2, W/2)
       ↓                              ↓
MaxPool2d(2)                 MaxPool2d(2)
       ↓                              ↓
Encoder_Y[2]: Conv (64→128)  Encoder_X[2]: Conv (64→128)
z_Y: (B, 128, H/4, W/4)      z_X: (B, 128, H/4, W/4)


Bottleneck:
───────────
torch.cat([z_Y, z_X]) → (B, 256, H/4, W/4)
ConvBlock(256→128)   → (B, 128, H/4, W/4)


Backward Pass (Decoding):
─────────────────────────
Current: (B, 128, H/4, W/4)
       ↓
TransposeConv(128→64)    → (B, 64, H/2, W/2)
       ↓
Concatenate with skip connections (with cross-attention):
[upsampled (B, 64),
 skip_Y_1 (B, 64),        ← From Encoder_Y, level 1
 attended_X_1 (B, 64)]    ← From Encoder_X, level 1, after cross-attention
→ (B, 192, H/2, W/2)
       ↓
ConvBlock(192→64)        → (B, 64, H/2, W/2)
       ↓
TransposeConv(64→32)     → (B, 32, H, W)
       ↓
Concatenate with initial skip connections:
[upsampled (B, 32),
 skip_Y_0 (B, 32),
 skip_X_0 (B, 32)]
→ (B, 96, H, W)
       ↓
ConvBlock(96→32)         → (B, 32, H, W)
       ↓
Conv1x1(32→1)            → (B, 1, H, W)
       ↓
Sigmoid                  → y_hat_HR in [0, 1]
```

## Key Design Decisions

### Why Cross-Attention Instead of Concatenation?

**Concatenation (Naive Approach)**:
```python
merged = torch.cat([decoder_features, skip_y, skip_x], dim=1)
# Problem: treats all features equally, no selective fusion
# Result: May fail to learn which parts of X_HR are relevant to Y_LR
```

**Cross-Attention (This Implementation)**:
```python
attended_x = CrossAttentionModule(skip_y, skip_x)
merged = torch.cat([decoder_features, skip_y, attended_x], dim=1)
# Benefit: attended_x is weighted combination of skip_x based on skip_y
# Result: Model learns to selectively fuse complementary information
```

### Why PLS Loss?

PLS (Partial Least Squares) regression finds directions in the X and Y spaces that maximize covariance. The **L_PLS** loss mimics this by forcing latent representations to align:

- **Without L_PLS**: Encoder_X and Encoder_Y_GT can learn separate latent spaces
- **With L_PLS**: Both encoders forced to find shared representation
- **Benefit**: Improves generalization and transfer learning capability

### Why Three Encoders?

1. **Encoder_Y**: Maps Y_LR to latent space
2. **Encoder_X**: Maps X_HR to latent space  
3. **Encoder_Y_GT**: Maps Y_HR (ground truth) to latent space

This allows:
- Computing PLS loss: `loss_pls = minimize_distance(z_X, z_Y_GT)`
- The model learns to map X_HR to similar latent space as the true high-res target
- During inference, only Encoder_Y and Encoder_X are used (faster)

## Typical Channel Progressions

| Config | Encoder Channels | Bottleneck | Decoder Channels | Notes |
|--------|-----------------|-----------|-----------------|-------|
| Small | 32→64→128 | 128 | 64→32→1 | Fast, less memory |
| Medium | 48→96→192 | 192 | 96→48→1 | Balanced (recommended) |
| Large | 64→128→256 | 256 | 128→64→1 | More capacity, slower |

## Performance Characteristics

- **Computational Complexity**: O(n·m·d²) per attention layer where n=H×W, m=H×W, d=embed_dim
- **Memory**: ~2-3× higher than standard U-Net due to attention weight matrices
- **Inference Speed**: ~20-30% slower than standard concatenation due to attention computation
- **Training Speed**: With perceptual loss (VGG), ~40-50% slower than simple L1 training

## Common Modifications

If you want to extend this architecture:

1. **Add Residual Connections in Decoder**:
   ```python
   output = decoder_block(merged) + upsampled
   ```

2. **Use Different Attention Mechanisms**:
   - Replace `CrossAttentionModule` with `FlashAttention` for efficiency
   - Add grouping if channels are very high

3. **Pre-training**:
   - Train Encoder_X on X_HR reconstruction task first
   - Then fine-tune entire model with PLS loss

4. **Multi-Scale Losses**:
   - Add losses at intermediate decoder levels
   - Helps with gradient flow and local detail preservation

---

For implementation details, see the source code in `ynet_pls_ca.py`.
