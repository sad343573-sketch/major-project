# Project: IT899 Report Methodology Update

## Objective
Update the Methodology chapter of the academic report (located in `IT899_Report__1___Copy_`) to reflect the latest project developments, including new models, Knowledge Graph (KG) integration, and comparative results.

## Core Mandates
- **Quality**: Content must be academic, technical, and formatted for LaTeX.
- **Originality**: Ensure all generated content is plagiarism-free and avoids "AI-typical" phrasing where possible, maintaining a formal scholarly tone.
- **Consistency**: Align the new methodology with the existing report's structure and terminology.

## Key Project Components
- **Old Report**: `IT899_Report__1___Copy_` contains the LaTeX source files.
- **Base Model**: `model.py` and `model_no_kg.py`.
- **Novelty (KG-based)**: `model_kg_novelty.py`, `conceptnet_graph.py`, and `build_conceptnet_db.py`.
- **Object Detection**: `object_detection.py` (YOLOv8 integration).
- **Evaluation**: `test_outputs_*/` and `results_*.txt` files.

## Workflow for Methodology Update
1. **Research Phase**:
   - Read the existing methodology section in the LaTeX files to understand the baseline description.
   - Analyze the new Python scripts to extract the technical details of the novelty (e.g., how ConceptNet is used, the ensemble of Vision-Language Transformers, etc.).
2. **Strategy Phase**:
   - Map out the new structure for the Methodology chapter.
   - Identify specific subsections to be added or modified (e.g., Knowledge Graph Integration, Novel Transformer Architecture).
3. **Execution Phase**:
   - Draft the new content.
   - Verify that all technical claims match the implementation in the code.
   - Format equations and citations for LaTeX.

## File Reference Map
- `model_kg_novelty.py`: Main implementation of the novel KG-enhanced model.
- `conceptnet_graph.py`: Logic for KG retrieval and graph construction.
- `object_detection.py`: Pre-processing and object feature extraction.
- `IT899_Report__1___Copy_/`: Directory containing `.tex` files for the report.
