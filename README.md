# Comparison of deep CNNs for vehicle image classification

Course project for CAP 6673 Data Mining and Machine Learning (Spring 2024).
It fine-tunes two ImageNet-pretrained convolutional networks, ResNet50 and
InceptionV3, on the Stanford Cars dataset and compares how they train.

This was coursework for Florida Atlantic University's MS in Artificial
Intelligence.

## Problem

Fine-grained vehicle recognition: classify a photo of a car into one of 196
make / model / year classes. The classes differ in small visual details and the
dataset has only about 16,000 images, so the task is hard for a model trained
for a few epochs. The project asks which of the two architectures is the better
starting point under the same training budget.

## Method

- **Data:** Stanford Cars (196 classes). 20% of the training images are moved
  to a validation set.
- **Models:** ResNet50 and InceptionV3 with ImageNet weights and frozen
  convolutional bases, each with a new global-average-pooling and softmax head.
- **Training:** Adam (learning rate 0.001 with a step-decay schedule),
  categorical cross-entropy, 10 epochs, batch size 256, mixed-precision
  (`mixed_float16`), early stopping and model checkpointing, TensorBoard logs.
- **Evaluation:** accuracy and loss on the validation set, plus macro and
  weighted precision, recall and F1.

## Results

![Training and validation curves](figures/training_validation_curves.png)

- InceptionV3 reaches about 23% validation accuracy after 10 epochs and its
  loss is still falling.
- ResNet50 stays near 1% accuracy, with an almost flat loss.
- Macro-averaged precision / recall / F1 reported in the paper are 0.0046 /
  0.0039 / 0.0035.

Both models are far from converged after 10 epochs with frozen bases, so this
is a comparison of early training behaviour, not of final accuracy.

Note: the prose in section IV of the report credits ResNet50 with the higher
accuracy. The plotted curves above, taken from the report's figures, show the
opposite.

## Repository layout

| Path | Contents |
|---|---|
| `src/resnet_inception_study.py` | Data preparation, both models, training, evaluation and plots (Google Colab export; the last revision of the code that survives) |
| `report/comparison-of-deep-cnns-for-vehicle-image-classification.pdf` | The project report |
| `figures/` | Training curves and the evaluation bar chart |

## How to run

The script is an export of a Google Colab notebook. It contains notebook-only
lines (`!pip install ...`, `!nvidia-smi`) and reads the dataset from Google
Drive, so run it in Colab:

1. Download the Stanford Cars dataset (images and annotations). It is not
   included in this repository.
2. Put `car_data.zip` in `MyDrive/data/` and the annotation files in
   `MyDrive/data/stanford_cars_dataset_annotations/`, or change the paths in
   `initialize_directories()` and `main()`.
3. Open a Colab notebook with a GPU runtime, mount Google Drive, paste the
   script into a cell and run it.

Known issues: the script imports `ngrok` and `psutil` but its `pip install`
line does not install `ngrok`; `ngrok` is unused, so delete that import. The
script saves its checkpoint as `best_model.h5`, so it is one revision older
than the run that produced the figures in the report.

Dependencies are listed in `requirements.txt`. The trained model file and the
TensorBoard event logs are not in the repository.

## License

MIT. See `LICENSE`. The Stanford Cars dataset is distributed separately under
its own terms.
