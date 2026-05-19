import os
import json

def rewrite_tracker(content, log_file):
    # Fix print_table definition
    old_table = '''def print_table(self):
        print("\\n" + "="*50)'''
    
    new_table_def = '''def print_table(self, file_path=None):
        out = "\\n" + "="*50 + "\\n"'''

    if "def print_table(self, file_path=None):" not in content:
        # replace print() statements in print_table with concatenating to 'out' string
        content = content.replace("def print_table(self):", "def print_table(self, file_path=None):")
        content = content.replace("        print(\"\\n\" + \"=\"*50)", "        out = \"\\n\" + \"=\"*50")
        content = content.replace("        print(\"ACADEMIC PERFORMANCE METRICS", "        out += \"\\nACADEMIC PERFORMANCE METRICS")
        content = content.replace("        print(\"=\"*50)", "        out += \"\\n\" + \"=\"*50")
        # Watch out for tabulate differences
        content = content.replace("        print(tabulate(self.history, headers=\"keys\", tablefmt=\"github\"))", "        out += \"\\n\" + tabulate(self.history, headers=\"keys\", tablefmt=\"github\")")
        content = content.replace("        print(\"=\"*50 + \"\\n\")", "        out += \"\\n\" + \"=\"*50 + \"\\n\"\\n        print(out)\\n        if file_path:\\n            with open(file_path, 'w') as f:\\n                f.write(out)")
    
    # Check if we correctly modified tracker call
    content = content.replace("tracker.print_table()", f"tracker.print_table('{log_file}')")
    
    # insert if i > 30 break
    target1 = "pbar.set_postfix({'loss': loss.item()})"
    replacement1 = "pbar.set_postfix({'loss': loss.item()})\\n            if i > 30: break"
    
    if "if i > 30: break" not in content and target1 in content:
        content = content.replace(target1, replacement1)

    return content

files_to_modify = [
    ("train.py", "results_baseline_kg.txt"),
    ("train_no_kg.py", "results_no_kg.txt"),
    ("train_kg_novelty.py", "results_kg_novelty.txt"),
    ("train_no_kg_novelty.py", "results_no_kg_novelty.txt")
]

for fname, log_file in files_to_modify:
    if os.path.exists(fname):
        with open(fname, 'r') as f:
            code = f.read()
        new_code = rewrite_tracker(code, log_file)
        with open(fname, 'w') as f:
            f.write(new_code)
        print(f"Updated {fname}")

def make_notebook(name, py_files, is_kg):
    cells = []
    
    # Basic cell
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\\n",
            "for dirname, _, filenames in os.walk('/kaggle/input'):\\n",
            "    for filename in filenames:\\n",
            "        print(os.path.join(dirname, filename))\\n"
        ]
    })
    
    for f_path in py_files:
        with open(f_path, 'r') as f:
            lines = f.readlines()
            
            # Remove local imports from our own files
            cleaned_lines = []
            for line in lines:
                if line.startswith("from dataset_loader ") or line.startswith("from object_detection ") or line.startswith("from conceptnet_graph ") or line.startswith("from model"):
                    continue
                # Overwrite dataset paths specifically in training loops
                line = line.replace('"captions.txt", "Images"', '"/kaggle/input/datasets/adityajn105/flickr8k/captions.txt", "/kaggle/input/datasets/adityajn105/flickr8k/Images"')
                # DB path
                line = line.replace("'conceptnet_en.db'", "'/kaggle/input/datasets/danishspiderman/conceptnet-en-db/conceptnet_en.db'")
                line = line.replace("Images/10815824_2997e03d76.jpg", "/kaggle/input/datasets/adityajn105/flickr8k/Images/10815824_2997e03d76.jpg")
                
                # Make matplotlib render in notebook
                if line.startswith("import matplotlib.pyplot as plt"):
                    cleaned_lines.append(line)
                    cleaned_lines.append("%matplotlib inline\\n")
                    continue
                
                if "plt.savefig(" in line:
                    cleaned_lines.append(line)
                    cleaned_lines.append("    plt.show()\\n")
                    continue
                
                cleaned_lines.append(line)
                
            cells.append({
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": cleaned_lines
            })

    nb = {
        "cells": cells,
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 4
    }
    
    with open(name, 'w') as f:
        json.dump(nb, f, indent=1)
    print(f"Created notebook {name}")


# Dependencies for each notebook
base_deps = ["dataset_loader.py", "object_detection.py"]

make_notebook("Kaggle_Baseline_KG.ipynb", base_deps + ["conceptnet_graph.py", "model.py", "train.py"], True)
make_notebook("Kaggle_No_KG.ipynb", base_deps + ["model_no_kg.py", "train_no_kg.py"], False)
make_notebook("Kaggle_KG_Novelty.ipynb", base_deps + ["conceptnet_graph.py", "model_kg_novelty.py", "train_kg_novelty.py"], True)
make_notebook("Kaggle_No_KG_Novelty.ipynb", base_deps + ["model_no_kg_novelty.py", "train_no_kg_novelty.py"], False)

