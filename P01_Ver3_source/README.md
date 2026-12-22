# P01 Ver3 source code

This folder exposes the Python files for direct review. The runnable organized project, complete annotated dataset, requirements, and metrics are available in [P01_Ver3_project.zip](../P01_Ver3_project.zip). Extract that archive before running evaluation or Gradio. The notebook at the repository root loads the complete project.

- scanner.py: preprocessing, geometry, rectification and enhancement
- robust.py: multi-candidate detector and edge/contrast scoring
- evaluate.py: comparative evaluation and export
- main.py: Gradio user interface
- validate_annotations.py: dataset checks
- test_scanner.py: automated tests
- stress_test.py: synthetic stress cases
- teammate_v5.py: preserved baseline from P01_Ver2/v5
