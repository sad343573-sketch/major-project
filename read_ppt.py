import collections 
import collections.abc
from pptx import Presentation

prs = Presentation("Major Project II - Mid Sem.pptx")
print("Extracting PPTX Slides:")
for i, slide in enumerate(prs.slides):
    text_runs = []
    for shape in slide.shapes:
        if not shape.has_text_frame:
            continue
        for paragraph in shape.text_frame.paragraphs:
            for run in paragraph.runs:
                text_runs.append(run.text)
    print(f"--- Slide {i+1} ---")
    print("\n".join(text_runs))
