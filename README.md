# Computer Vision for Robotic Soccer

Academic machine learning project focused on supervised computer vision tasks over a robotic soccer image dataset.

The project includes two related tasks:

- Object classification from cropped bounding boxes.
- Bounding-box center regression from full images and target object classes.

The work was implemented with Python, PyTorch and torchvision, using MobileNetV2-based models, data augmentation, weighted loss functions and a short fine-tuning stage for the regression model.

## Technologies

- Python
- PyTorch / torchvision
- NumPy, pandas and scikit-learn
- Matplotlib
- MobileNetV2

## Repository Contents

- `h2-1.ipynb`: classification task notebook.
- `h2-2.ipynb`: regression task notebook.
- `h2-report.ipynb`: notebook used for report/figure support.
- `report.pdf`: final academic report.
- `report_figures/`: generated training and validation plots.
- `models/*.csv`: training histories and evaluation logs.
- `models/cls2id.json`: class mapping used in the classification task.

The full image dataset and trained `.pt` weights are not included in this GitHub-ready folder to keep the repository lightweight. The original local archive keeps those assets.

## Results Summary

- Best validation accuracy for classification: about `0.970`.
- Best validation Macro-F1 for classification: about `0.939`.
- Best regression validation MAE after fine-tuning: about `72.86 px`.

These values come from the saved training logs included in `models/`.

## Notes

This was an academic project, so the main goal was to practice the complete workflow: dataset preparation, model training, metric evaluation, result visualization and technical reporting.
