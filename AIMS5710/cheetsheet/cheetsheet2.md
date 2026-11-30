### Transformer

#### Additive Attention

RNN → Information Bottleneck + Fixed Alignment + Poor Long-range Dependency

Alignment Score:\[ e_{t,i}=W_1\tanh(W_2[s_{t-1};h_i]+b_2)+b_1 \] → Preserve Original Information + Fuse Feature

Attention Weight:\[ \alpha_{t,i}=\frac{\exp(e_{t,i})} {\sum_{j=1}^{n}\exp(e_{t,j})} \] → Convert Score into Weight

Context Vector:\[ c_t=\sum_{i=1}^{n}\alpha_{t,i}h_i \] → Aggregate Information

#### Scaled Dot-Product Attention

\[ X\in\mathbb R^{N\times D} \] → N = Number of Sequence Tokens，D = Feature Dimension per Token

$Q=XW_Q$ → What I need；$K=XW_K$ → What I match；$V=XW_V$ → What I provide

Seperate Projection + Asymmetric Mapping → Decouple Similarity Measurement from Information Aggregation → More Expressive

Alignment Score: \[ S=\frac{QK^\top}{\sqrt{d_k}} \] → Compute Pairwise Similarity + Avoid Gradient Vanishing

Attention Weight: $A_{ij}=\frac{\exp(S_{ij})}{\sum_{k=1}^{N}\exp(S_{ik})}$ → Normalize Scores into Probability Distribution

Context Vector: $Z_i=\sum_{k=1}^{N}A_{ik}V_k$ → Aggregate Value Features

#### Multi-Head Attention

\[ d_k=d_v=\frac{D}{h} \]，\[ \mathrm{head}^{(i)}= \operatorname{Attention} (XW^{(i)}_Q,XW^{(i)}_K,XW^{(i)}_V) \]，\[ H= \operatorname{Concat} (\mathrm{head}^{(1)},\ldots,\mathrm{head}^{(h)})W_O \]

\[ \mathrm{Params}_{\mathrm{MHA}} =\underbrace{3D^2}_{Q,K,V} +\underbrace{D^2}_{W_O} =4D^2 \]；$\mathrm{Time}_{\mathrm{MHA}}=\underbrace{4ND^2}_{XW_Q,XW_K,XW_V,HW_O}+\underbrace{2N^2D}_{QK^\top,\ AV}$ → $O(N^2D)$

**→ Multi-Head → Different Projection per Head → Multiple Representation Subspaces → Diverse Relationships**

#### Transformer Block

Position Embedding:\[ PE_{(pos,2i)} =\sin\left(\frac{pos}{10000^{2i/D}}\right) \] + \[ PE_{(pos,2i+1)} =\cos\left(\frac{pos}{10000^{2i/D}}\right) \] → \[ X=E_{\mathrm{token}}+E_{\mathrm{position}} \]
**→ Positional Encoding → Inject Position → Introduce Sequential Information**

Self-Attention:\[ Z=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V \]
**→ Model Bidirectional Dependencies → Capture Intra-Sequence Relationships → Global Information Aggregation**

Masked Self-Attention:\[ Z=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V \]
**→ Mask Future Tokens → Prevent Information Leakage → Enable Autoregressive Generation**

Cross-Attention:\[ Z=\operatorname{softmax}\left(\frac{Q_{\mathrm{dec}}K_{\mathrm{enc}}^\top}{\sqrt{d_k}}\right)V_{\mathrm{enc}} \]
**→ Cross-Sequence Alignment → Retrieve Relevant Source Information → Context-Aware Generation**

Feed-Forward Network:\[ \operatorname{FFN}(x)=\operatorname{ReLU}(xW_1+b_1)W_2+b_2 \]
**→ Expand Feature Dimension → Nonlinear Feature Transformation → Enhance Representation Capacity**

Layer Normalization:\[ \operatorname{LN}(x)_j=\gamma_j\frac{x_j-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta_j \quad \mu=\frac1D\sum_{j=1}^{D}x_j \quad \sigma^2=\frac1D\sum_{j=1}^{D}(x_j-\mu)^2 \]
**→ Normalize Across Features of Each Token → Independent of Batch Statistics → Stabilize Feature Scale → Improve Training Stability**

Residual Connection:\[ y=x+F(x) \]
**→ Identity Path → Direct Gradient Flow → Mitigate Vanishing Gradients → Enable Deeper Networks**

#### Transformer Architecture

Post-LN:$Z_l'=\operatorname{LN}\!\left(Z_{l-1}+\operatorname{MSA}(Z_{l-1})\right)$ → $Z_l=\operatorname{LN}\!\left(Z_l'+\operatorname{FFN}(Z_l')\right)$

Encoder:Embedding + PE → (Self-Attention → Add & Norm → FFN → Add & Norm) x L

Decoder:Embedding + PE → (Masked Self-Attention → Add & Norm → Cross-Attention → Add & Norm → FFN → Add & Norm) x L → Linear + Softmax

Training:Teacher Forcing → Ground-Truth Previous Tokens → Masked Attention → Parallel Prediction → Cross-Entropy Loss

Inference:Begin with BOS → Previous Generated Tokens → Predict Next Token → Append Token → Repeat Until EOS

\[ P_\theta(y_{1:T}\mid X) =\prod_{t=1}^{T}P_\theta(y_t\mid y_{<t},X) \] → \[ L=-\sum_{t=1}^{T} \log P_\theta(y_t\mid y_{<t},X) \]

#### Transformer vs. RNN vs. CNN

| Property                | RNN                       | CNN                        | Transformer                   |
| ----------------------- | ------------------------- | -------------------------- | ----------------------------- |
| Information Mixing      | Recurrent                 | Convolution                | Attention                     |
| Receptive Field         | Historical State          | Local Region               | Global                        |
| Dependency              | Sequential                | Layer                      | Direct                        |
| Parallel Training       | No                        | Yes                        | Yes                           |
| Long-Range Dependencies | Difficult                 | Requires Depth             | Easy                          |
| Position Information    | Implicit Sequential Order | Implicit Spatial Structure | External Positional Embedding |

### ViT

#### Patch Embedding

Input Image:\[ X\in\mathbb R^{H\times W\times C} \]，Patch Size:\[ P\times P \] → Number of Patches:\[ N=\frac{HW}{P^2} \]

Flattened Patches:\[ X_p\in\mathbb R^{N\times(P^2C)} \] **→ Split Image into Patches → Tokenize Visual Input**

Linear Projection:\[ E_X=X_pW_E,\quad W_E\in\mathbb R^{(P^2C)\times D} \] **→ Learnable Patch Embedding → Align with Transformer Width**

Input Embedding:\[ Z_0=[x_{\mathrm{cls}};E_X]+E_{\mathrm{pos}}\in\mathbb R^{(N+1)\times D} \] → **Add Positional Encoding → Preserve Representation + Spatial Information**

####ViT Architecture

Only Use Pre-LN Transformer Encoder:\[ Z_l'=Z_{l-1}+\operatorname{MSA}(\operatorname{LN}(Z_{l-1})) \] → \[ Z_l=Z_l'+\operatorname{FFN}(\operatorname{LN}(Z_l')) \]

Training:$\hat{p}=\operatorname{softmax}\!\left(W_{\text{cls}}\,\operatorname{LN}\!\left(Z_L^{[\text{CLS}]}\right)+b\right)$，$\mathcal{L}=-\sum_{c=1}^{C}y_c\log\hat{p}_c$ **→ CLS Token → Learnable Summary Slot → Aggregates Image Info**

Computational Complexity = \[ O(N^2D) \] = \[ O\left(\frac{H^2W^2D}{P^4}\right) \] **→ Smaller Patch Size → More Tokens → Finer Spatial Details but Extremely Higher Computational Cost**

#### ViT vs. CNN

| Property               | CNN                   | ViT                       |
| ---------------------- | --------------------- | ------------------------- |
| Basic Unit             | Feature Map           | Patch Token               |
| Information Mixing     | Convolution           | Self-Attention            |
| Receptive Field        | Local to Global       | Global                    |
| Spatial Inductive Bias | Strong                | Weak                      |
| Feature Aggregation    | Static Learned Kernel | Dynamic Attention Weights |
| Data Efficiency        | Generally Higher      | Generally Lower           |

### VAE

#### AE vs. VAE

| Property        | AE                             | VAE                                                          |
| --------------- | ------------------------------ | ------------------------------------------------------------ |
| Encoder Output  | Fixed Vector \[ z=g_\phi(x) \] | Distribution Parameters \[ z\sim\mathcal N(\mu,\operatorname{diag}(\sigma^2)) \] |
| Latent Variable | Deterministic                  | Stochastic                                                   |
| Latent Space    | Unconstrained Distribution     | Prior-Regularized                                            |
| Loss            | MSE                            | Reconstruction + KL                                          |
| Main Purpose    | Representation Learning        | Generative Modeling                                          |

#### Variational Inference

Prior:$p(z)=\mathcal{N}(0,I)$；Likelihood:$p_\theta(x\mid z)$；True Posterior:$p_\theta(z\mid x)$；Approximate Posterior:$q_\phi(z\mid x)\approx p_\theta(z\mid x)$

Optimization Objective:\[ \max_\theta\log p_\theta(x) \] → Maximize Probability of Generating Real Data $x$

Marginal Likelihood:\[ p_\theta(x)=\int p_\theta(x\mid z)p(z)\,dz \] → Intractable Integral → Introduce Variational Inference

ELBO:\[ \log p_\theta(x)\geq \mathbb E_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)] -D_{\mathrm{KL}}(q_\phi(z\mid x)\|p(z)) \] → Surrogate Objective: Maximize ELBO → Optimize Distribution Parameters

Gradient Descent:$\max_{\theta,\phi} \mathrm{ELBO} \iff \min_{\theta,\phi} (-\mathrm{ELBO}) = \min_{\theta,\phi} \mathcal{L}_{\mathrm{VAE}}$

#### VAE Loss

Reconstruction Loss:\[ L_{\mathrm{recon}} =-\mathbb E_{z\sim q_\phi(z\mid x)} [\log p_\theta(x\mid z)] \approx \frac{1}{2}\sum_{i=1}^{m}\|\hat{x}^{(i)}-x^{(i)}\|_2^2 \quad \text{or} -\sum_{i=1}^{m}\sum_{j=1}^{D}\Big[x_j^{(i)}\log \hat{x}_j^{(i)}+(1-x_j^{(i)})\log(1-\hat{x}_j^{(i)})\Big] \]
**→ Negative Log-Likelihood Penalty (Encourage High Likelihood of Original Input) → Preserve Input Information → Improve Reconstruction Quality**

KL Loss:\[ L_{\mathrm{KL}} =D_{\mathrm{KL}}(q_\phi(z\mid x)\|p(z)) =\frac12\sum_{j=1}^{d_z} \left(\mu_j^2+\sigma_j^2-\log\sigma_j^2-1\right) \] 
**→ Mean Penalty (Encourage Mean toward 0) + Variance Penalty (Encourage Variance toward 1) → Prior Matching → Regularize Latent Space**

Reparameterization Trick:\[ z=\mu_\phi(x)+\sigma_\phi(x)\odot\epsilon \] → Sample External Noise $\epsilon \sim \mathcal{N}(0,I)$ as Constant
**→ Separate Randomness from Learnable Parameters → Differentiable Sampling Path → Enable Backpropagation**

Log Variance:\[ v=\log\sigma^2 \] → \[ \sigma=\exp\left(\frac12v\right) \]
**→ Predict Log Variance → Unconstrained Network Output → Ensure Positive Variance**

#### Training

1. $x \sim q_{\mathrm{data}}(x)$
2. $(\mu, \log\sigma^2) = \mathrm{Encoder}_\phi(x)$
3. $\epsilon \sim \mathcal{N}(0, I)$, $\quad z = \mu + \sigma \odot \epsilon$
4. $\hat{x} = \mathrm{Decoder}_\theta(z)$
5. $L = -\mathbb{E}_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)] + D_{\mathrm{KL}}\!\left(\mathcal{N}(\mu, \sigma^2 I)\,\Vert{}\,\mathcal{N}(0, I)\right)$
6. $\phi \leftarrow \phi - \eta\nabla_\phi L$, $\quad \theta \leftarrow \theta - \eta\nabla_\theta L$

#### Inference

1. $z \sim \mathcal{N}(0, I)$
2. $\hat{x} = \mathrm{Decoder}_\theta(z)$

#### DDPM

#### VE vs. DDPM

| Property         | VAE               | DDPM                 |
| ---------------- | ----------------- | -------------------- |
| Generation       | One-Step          | Multi-Step           |
| Latent Variables | \(z\)             | \(x_1,\ldots,x_T\)   |
| Prior            | Gaussian          | Gaussian             |
| Forward Process  | Learnable Encoder | Fixed Noise Schedule |
| Reverse Process  | Decoder           | Learnable Denoiser   |
| Generation Speed | Faster            | Slower               |

#### Forward Diffusion

$\beta_t$ = Step Noise Variance，$\alpha_t = 1 - \beta_t$ = Single-Step Signal Retention，$\bar{\alpha}_t = \prod_{i=1}^{t}\alpha_i$ = Cumulative Signal Retention

\[ \operatorname{Var}(aX)=a^2\operatorname{Var}(X) \] → \[ (\sqrt{\bar\alpha_t})^2+ (\sqrt{1-\bar\alpha_t})^2=1 \] → Variance Preserving

Forward Transition Distribution:\[ q(x_t\mid x_0)= \mathcal N(\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)I) \] → \[ x_t=\sqrt{\bar\alpha_t}x_0 +\sqrt{1-\bar\alpha_t}\epsilon_t \quad \epsilon_t\sim\mathcal N(0,I) \]
**→ Signal Attenuation + Gaussian Noise Injection → Arbitrary-Step Direct Sampling → Destroy Original Information**

#### Reverse Diffusion

Conditional Reverse Posterior:\[ q(x_{t-1}\mid x_t,x_0) =\mathcal N(\mu_q(x_t,x_0),\tilde\beta_tI) \] → \[ \mu_q(x_t,x_0) = \frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})} {1-\bar\alpha_t}x_t + \frac{\sqrt{\bar\alpha_{t-1}}\beta_t} {1-\bar\alpha_t}x_0 \quad \tilde\beta_t= \frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t \]

Learnable Reverse Transition:\[ p_\theta(x_{t-1}\mid x_t) =\mathcal N(\mu_\theta(x_t,t),\sigma_t^2I) \]

True Reverse Transition:\[ q(x_{t-1}\mid x_t) \] → Intractable Marginalization Over Unknown Data Distribution $q(x_0)$

Conditional Reverse Posterior:\[ q(x_{t-1}\mid x_t,x_0) =\mathcal N(\mu_q(x_t,x_0),\tilde\beta_tI) \] → \[ \mu_q(x_t,x_0) = \frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})} {1-\bar\alpha_t}x_t + \frac{\sqrt{\bar\alpha_{t-1}}\beta_t} {1-\bar\alpha_t}x_0 \quad \tilde\beta_t= \frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t \] → Tractable Posterior → Ground-Truth Target

Learnable Reverse Transition:\[ p_\theta(x_{t-1}\mid x_t) =\mathcal N(\mu_\theta(x_t,t),\sigma_t^2I) \] → Approximate with Neural Network

#### DDPM Loss

\[ L_{\mathrm{DDPM}} =L_{\mathrm{recon}}+L_{\mathrm{prior}}+L_{\mathrm{consistency}} \]

- \[ L_{\mathrm{prior}} =D_{\mathrm{KL}}(q(x_T\mid x_0)\|p(x_T)) \]:Prior Matching → Align Terminal Noise with Standard Gaussian → Constant / No Learnable Parameters
- \[ L_{\mathrm{recon}} =-\mathbb E_q[\log p_\theta(x_0\mid x_1)] \]:Reconstruction → Final-Step Pixel Recovery → Restore Clean Data Sample
- \[ L_{\mathrm{consistency}} =\sum_{t=2}^{T}\mathbb E_{q(x_t\mid x_0)} \big[ D_{\mathrm{KL}}(q(x_{t-1}\mid x_t,x_0) \|p_\theta(x_{t-1}\mid x_t))\big] \]:Denoising Consistency → Match Predicted Reverse Transition with Ground-Truth Posterior → Core Training Signal

#### Predicting Noise

| Prediction Target          | Meaning                         | Pros                                                         | Cons                                                         |
| :------------------------- | :------------------------------ | :----------------------------------------------------------- | :----------------------------------------------------------- |
| \(\mu_\theta(x_t,t)\)      | Predict Reverse Transition Mean | Directly Matches Reverse Markov Transition \(p_\theta(x_{t-1}\mid x_t)\) | Target Scale Varies Across Time Steps → Hard to optimize     |
| \(\hat x_\theta(x_t,t)\)   | Predict Original Clean Image    | Direct Recovery of \(x_0\)                                   | Difficult at high noise levels → Nearly Impossible           |
| \(\epsilon_\theta(x_t,t)\) | Predict Added Noise             | Stationary Target Distribution \(\mathcal{N}(0,I)\); Preserves High-Frequency Details; Best Stability & Quality | Requires Multi-Step Iterative Subtraction to Recover \(x_0\) |

Inference Reconstruction:\[ \epsilon_\theta(x_t,t) \approx \epsilon \] → \[ \hat x_0 = \frac{x_t - \sqrt{1-\bar\alpha_t}\epsilon_\theta(x_t,t)}{\sqrt{\bar\alpha_t}} \] → \[ \mu_\theta(x_t,t) = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta(x_t,t)\right) \]
**→ Estimate Original Clean Image $\hat x_0$ → Compute Reverse Transition Mean $\mu_\theta$ → Enable Iterative Reverse Diffusion**

Training Objective:\[ L_{\mathrm{simple}} = \mathbb E_{x_0,t,\epsilon} \left[\|\epsilon-\epsilon_\theta(x_t,t)\|_2^2\right] = \mathbb E_{x_0,t,\epsilon} \left[ \left\| \epsilon-\epsilon_\theta \left( \sqrt{\bar\alpha_t}x_0+ \sqrt{1-\bar\alpha_t}\epsilon,t \right) \right\|_2^2 \right] \]
**→ Noise Prediction Error Penalty → Encourage Predicted Noise to Match Actual Noise → Drop Complex ELBO Weighting → Stabilize Training**

#### Training

1. \[ x_0\sim q_{\mathrm{data}}(x) \]
2. \[ t\sim\operatorname{Uniform}\{1,\ldots,T\} \]，\[ \epsilon\sim\mathcal N(0,I) \]
3. \[ x_t=\sqrt{\bar\alpha_t}x_0+ \sqrt{1-\bar\alpha_t}\epsilon \]
4. \[ L=\|\epsilon-\epsilon_\theta(x_t,t)\|_2^2 \]
5. \[ \theta\leftarrow\theta-\eta\nabla_\theta L \]

#### Inference

1. \[ x_T\sim\mathcal N(0,I) \]
2. \[ \hat\epsilon=\epsilon_\theta(x_t,t) \]
3. \[ \mu_\theta(x_t,t)= \frac1{\sqrt{\alpha_t}} \left( x_t-\frac{1-\alpha_t}{\sqrt{1-\bar\alpha_t}} \epsilon_\theta(x_t,t) \right) \]
4. \[ x_{t-1}=\mu_\theta(x_t,t)+\sigma_t z \]，\[ z\sim\mathcal N(0,I) \]

### LLM

#### LLM Architecture

| Property        | Encoder-Only   | Encoder-Decoder                | Decoder-Only              |
| --------------- | -------------- | ------------------------------ | ------------------------- |
| Representative  | BERT           | T5                             | GPT                       |
| Attention       | Bidirectional  | Bidirectional + Causal + Cross | Causal                    |
| Main Capability | Understanding  | Text-to-Text Transformation    | Generation                |
| Usage           | Classification | Translation / Summarization    | Autoregressive Generation |

#### Tokenization

Raw Text → Tokenization → Token IDs → Embedding Vectors → Transformer

Subword Tokenization → Split Rare Words into Known Subwords → Reduce Out-of-Vocabulary Problem

| **Property**         | **BPE** / BBPE                                               | **WordPiece**                                                |
| -------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| Representative       | GPT                                                          | BERT                                                         |
| Merge Criterion      | $$(a^*,b^*)=\arg\max_{(a,b)} \operatorname{freq}(a,b)$$      | $$\operatorname{score}(a,b) =\frac{\operatorname{freq}(a,b)} {\operatorname{freq}(a)\operatorname{freq}(b)}$$ |
| Tokenization Process | Init Char/Byte Vocab → Iteratively Merge Highest-Freq Adjacent Pair → Update Corpus | Init Char Vocab (`##` Prefix for Non-Initial) → Iteratively Merge Highest-Score Adjacent Pair → Update Corpus |

#### BERT

Masked Language Modeling (MLM):Corrupt Input Tokens → Predict Original Tokens from Bidirectional Context → Learn Token-Level Contextual Representation

- **Overall (15% Selection)**:Balances Training Efficiency & Context Preservation
- **80% Mask Token**:Forces Pure Bidirectional Context Inference → Prevents Direct Information Leakage
- **10% Random Token**:Forces Active Context Verification & Error Correction → Prevents Blind Trust in Input Tokens
- **10% Unchanged Token**:Bridges Pre-training vs. Fine-tuning Distribution Mismatch → Preserves Lexical Identity Within Contextualized Representations

Next Sentence Prediction (NSP):Input Sentence Pair → Binary Classification → Learn Sentence-Level Relationships

#### T5

Unified Task Representation:$\text{Input} [\text{Task Prefix} + \text{Raw Text}] \xrightarrow{\text{Encoder-Decoder}} \text{Output} [\text{Target Text String}]$
→ Cast ALL NLP Tasks (Classification, Regression, Summarization, Translation) into Identical `Text Input → Text Output` Format

Continuous Spans:Span-Level Denoising → Sentinel Tokens → Positional Anchor + Delimiter Aligning Encoder Gaps with Concatenated Decoder Outputs

#### GPT

| **Property**     | GPT-1                                                        | GPT-2                                                        | GPT-3                                                       |
| ---------------- | ------------------------------------------------------------ | ------------------------------------------------------------ | ----------------------------------------------------------- |
| Parameters       | 117M                                                         | 1.5B                                                         | 175B                                                        |
| Core Paradigm    | Pretraining + Fine-Tuning                                    | Zero-Shot Learning                                           | In-Context Learning                                         |
| Key Breakthrough | Unsupervised generative pretraining transfers to downstream tasks | Task-agnostic multitask learning without task-specific fine-tuning | Scaling Laws & Emergent abilities via prompt-based learning |

#### RLHF

Next Token Prediction ≠ Instruction Following ≠ Human Preference Alignment

Reinforcement Learning from Human Feedback → InstructGPT → Helpful + Honest + Harmless

1. Supervised Fine-Tuning:Human Demonstrations → Learn Desired Responses → Improve Instruction Following
2. Reward Model:Human Preference Rankings → Score Responses by Quality → Approximate Human Preferences
3. Proximal Policy Optimization:Reward Signal + KL Penalty → Optimize Generation Policy Safely → Align Model Output with Human Preferences

#### CoT

Chain of Thought:Question → Intermediate Reasoning Steps → Final Answer

Generate Intermediate Reasoning Steps → Provide Additional Context → Simplify Subsequent Predictions → Improve Reasoning Accuracy

- Zero-Shot CoT → Provide Reasoning Instruction → Elicit Existing Reasoning Capability
- Few-Shot CoT → Provide Worked Reasoning Examples → Guide Reasoning Process
- Self-Consistency → Sample Multiple Reasoning Paths → Majority Voting → Reduce Individual Reasoning Errors

Prompt-Based Reasoning Enhancement → No Parameter Updates
