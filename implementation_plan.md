# Implementation Plan: Image Captioning with Knowledge Graph

The goal is to implement the end-to-end model described in the paper "Improving Efficiency Image Captioning by Using Attention Mechanism Combined with Knowledge Graph".

## Proposed Changes

We will build a Python project to train and evaluate the image captioning system. 

### Data & Resources
- **Images & Captions**: From the user's dataset (`Images/` and [captions.txt](file:///c:/Users/Abhijit/Desktop/New%20folder/captions.txt)).
- **ConceptNet Database**: [assertions.csv](file:///c:/Users/Abhijit/Desktop/New%20folder/assertions.csv) which will be used to extract relations for the knowledge graph.

### System Architecture
Based on the provided details, the project will consist of the following main components:
1. **Object Detection**: YOLOv8 (using `ultralytics`) to identify objects in images.
2. **Feature Extraction**: A pre-trained CNN (e.g., ResNet) to extract feature vectors for the segmented and whole images.
3. **Attention & Knowledge Graph**:
    - Identify `Main_Object` and `Att_Object` (Top 3 related objects per image slice).
    - Query `ConceptNet` offline subset extracted from [assertions.csv](file:///c:/Users/Abhijit/Desktop/New%20folder/assertions.csv) to find relations (`Rel(M-M)`, `Rel(M-A)`, `Rel(A-A)`).
    - Construct the KG and extract keywords.
4. **Textual & Image Embeddings**:
    - Textual: Transformer Encoder over extracted keywords and annotations combined with ConceptNet.
    - Image: Image features + ConceptNet features.
5. **Caption Generation**:
    - Final decoder component that combines KG representations and Image Embeddings to generate string captions.

### File Structure
#### [NEW] `dataset_loader.py`
To process [captions.txt](file:///c:/Users/Abhijit/Desktop/New%20folder/captions.txt) and `Images/`, outputting batches for the model.
#### [NEW] `conceptnet_graph.py`
Helper to parse the 10GB [assertions.csv](file:///c:/Users/Abhijit/Desktop/New%20folder/assertions.csv) (by filtering for English terms) and build an efficient lookup structure or SQLite DB to find relationships given entities.
#### [NEW] `object_detection.py`
Wrapper around YOLO to output bounding boxes, crop image segments, and pick main/att objects based on area/attention.
#### [NEW] `model.py`
The PyTorch models: Image Encoder, Textual Encoder + Transformer, KG embedding integrator, and Captioning Decoder.
#### [NEW] `train.py`
The training loop for optimizing the model, generating predictions, and logging sizes, dimensionalities, and intermediate values as requested by the user.

## Verification Plan
### Automated Tests
- Run scripts on a single batch to verify shapes and tensor math.
### Manual Verification
- Output intermediate information (e.g. number of objects detected per image, number of feature vectors, their size) per the user requirement.
- Print final generated captions on exactly 3 sample images comparing true vs generated captions.
