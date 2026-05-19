# Objective 1: Qualitative Analysis of Captions (Baseline vs Proposed Framework)

### Structure & Content for Drawing

This diagram should show a clear, parallel evaluation pipeline to demonstrate how the Proposed Framework (using the Knowledge Graph) fills semantic gaps compared to a Standard Baseline (like a standard CNN-RNN). 

**Layout Idea:** Two parallel pathways (Baseline vs. Proposed) feeding into a central Analysis Engine.

#### Box 1: Standard Baseline Captioner (Top Left)
**Title:** Standard Baseline Model 
**Content to write inside:**
- Input: Image Tensor $I \in \mathbb{R}^{H \times W \times 3}$
- Process: Standard sequence generation without explicit relationship modeling.
- Output Distribution: $P_{baseline}(w_t \mid w_{<t}, I)$
- Generated Sequence: $S_{base} = [w_1, w_2, ..., w_{T_1}]$

#### Box 2: Proposed KG-Enriched Attention Framework (Top Right)
**Title:** Proposed Framework (Knowledge Graph & Attention)
**Content to write inside:**
- Input: Image Tensor $I$, and Knowledge Graph Sparse Matrix $W_{conceptnet}$
- Process: Generates sequences conditioned on explicitly extracted object nodes and semantic edges.
- Output Distribution: $P_{proposed}(w_t \mid w_{<t}, I, G_{augmented})$
- Generated Sequence: $S_{prop} = [w_1, w_2, ..., w_{T_2}]$

#### Box 3: Qualitative Factuality & Semantic Gap Calculation (Center)
**Title:** Semantic Grounding & Performance Evaluation
**Content to write inside:**
- Target Detection: Identify set of Ground-Truth Objects $O_{truth} = \bigcup \hat{c}_i$ in Image $I$
- Parsing: Map generated sentences $S_{base}$ and $S_{prop}$ into token sets $W_{base}$ and $W_{prop}$
- Gap Calculation 1: $Gap_{base} = O_{truth} \setminus W_{base}$
- Gap Calculation 2: $Gap_{prop} = O_{truth} \setminus W_{prop}$
- Inference Formulation: Is $|Gap_{prop}| < |Gap_{base}|$?

#### Box 4: Analysis Outcomes (Bottom)
**Title:** Demonstrated Advantages
**Content to write inside:**
- Identifies missing explicit descriptive details in $S_{base}$ (Hallucination/Omission).
- Quantifies added semantic correctness and commonsense reasoning captured by $S_{prop}$.

---

# Objective 2: End-to-End Image Captioning Pipeline with Attention

### Structure & Content for Drawing

This objective outlines the temporal decoding steps (CNN → Attention → RNN Decoder) using explicit mathematical equations representing the vector alignments at generation step $t$.

**Layout Idea:** Top-to-bottom sequence flow: Spatial Encoding → Global Mathematical Attention Loop → Sequence Decoding.

#### Box 1: Spatial Encoder (Top)
**Title:** CNN Spatial Feature Extractor
**Content to write inside:**
- Initial Tensor: $X \in \mathbb{R}^{H \times W \times C}$
- Feature Extraction: Output Spatial Map $F \in \mathbb{R}^{14 \times 14 \times 512}$
- Vectorization: Flatten $F$ into spatial regions $V = [v_1, v_2, ..., v_L]$ where $v_i \in \mathbb{R}^{512}$ and $L = 196$.

#### Box 2: Dynamic Spatial Attention Mechanism Iteration at Timestep 't' (Middle)
**Title:** Dynamic Attention Calculation at Time Step '$t$'
**Content to write inside:**
- Inputs: Spatial Vectors $V$ and Prior Decoder State $h_{t-1}$
- Additive Alignment Score: $e_{t,i} = W_{att}^\top \tanh(W_v v_i + W_h h_{t-1})$
- Normalization (Softmax): $\alpha_{t,i} = \frac{\exp(e_{t,i})}{\sum_{j=1}^L \exp(e_{t,j})}$ (Condition: $\sum \alpha_{t,i} = 1$)
- Context Calculation: $\mathbf{c}_t = \sum_{i=1}^L \alpha_{t,i} \mathbf{v}_i$

#### Box 3: RNN Latent Sequence Generation (Bottom)
**Title:** RNN Decoding at Time Step '$t$'
**Content to write inside:**
- Cell Update: Feed $[\mathbf{E}[y_{t-1}]; \mathbf{c}_t]$ and prior states to LSTM.
- Math hidden state: $h_t, C_t = \text{LSTMCell}(\text{input}, h_{t-1}, C_{t-1})$
- Output Projection: $\mathbf{z}_t = W_{out} \mathbf{h}_t + b_{out}$
- Probability Output: Target $\hat{y}_t \sim P(y_t | y_{<t}, X) = \text{Softmax}(\mathbf{z}_t)$

---

# Objective 3: ConceptNet Commonsense Knowledge Integration

### Structure & Content for Drawing

This focuses on expanding the finite objects from the image outward using a massive external knowledge database to build a structured scene representation spanning the "Semantic Gap."

**Layout Idea:** Start with localized objects, query them against a background "Knowledge Matrix," filter edges, and produce the final multi-relational graph.

#### Box 1: Extracted Local Entity Nodes (Top)
**Title:** Local Object Nodes Detection
**Content to write inside:**
- Salient Network Identification: Extraction of $N_{image} = \{n_1, n_2, \ldots, n_k\} \subseteq V_{vocab}$
- Output: Nodes grounded physically in the image space via confidence thresholds.

#### Box 2: ConceptNet Knowledge Expansion Engine (Center)
**Title:** ConceptNet Knowledge Projection Engine
**Content to write inside:**
- Offline DB: Load ConceptNet Universal Sparsity Matrix $\mathcal{W} \in \mathbb{R}^{|V| \times |R| \times |V|}$
- Tuple Generation: For all node pairs $(n_i, n_j) \in N_{image} \times N_{image}$
- Database Query: Retrieve relation weights $w_{i,r,j}$ for potential edge attributes $r \in \{\text{IsA}, \text{PartOf}, \text{UsedFor}, \text{RelatedTo}\}$.

#### Box 3: Adjacency Weight Filtering & Subgraph Extraction (Lower Middle)
**Title:** Dynamic Weight Thresholding
**Content to write inside:**
- Condition: Retain relations where semantic weight $w_{i,r,j} > \lambda_{threshold}$
- Formulation: Create set of Semantic Edges $E_{sem} = \{(n_i, r, n_j) \mid w_{i,r,j} > \lambda_{threshold}\}$

#### Box 4: Enriched Output Representation (Bottom)
**Title:** Semantically Enriched Graph Construction
**Content to write inside:**
- Assembly: Build $G_{augmented} = (N_{image}, E_{sem} \cup E_{spatial})$
- Triple Flattening: Graph is serialized into sequence representations.
- Final Output: Embedded output representation tensor $\mathbf{M}_{graph}$, effectively closing the spatial-semantic gap for the captioning decoder pipeline.
