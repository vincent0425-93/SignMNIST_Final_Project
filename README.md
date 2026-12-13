# Sign Language Image Similarity Using a Siamese Network

This project investigates image similarity and metric learning using a Siamese Neural Network on the Sign Language MNIST dataset. It adapts a Fashion MNIST similarity model and improves its matching performance through controlled parameter experiments.

The task is to determine whether two hand gesture images represent the same letter, rather than directly classify a single image into one of 24 classes.

## Project Resources

- [Final Project Report (HTML)](https://vincent0425-93.github.io/SignMNIST_Final_Project/)
- [Dataset](./Dataset/)
- [Reference Papers](./Reference%20Papers/)
- [Presentation Slides](./Presentation%20Slides/)
- [Source Code](./Source%20Code/)
- [Experimental Results](./Experimental%20Results/)

## Experimental Results

| Metric | Final Baseline | Improved Model |
|---|---:|---:|
| Training Accuracy | 75.8143% | 98.0664% |
| Validation Accuracy | 75.7018% | 97.9386% |
| Test Accuracy | 74.4172% | 92.3805% |
| Test Loss | 0.175898 | 0.062136 |
| Mean Same-Class Distance | 0.2662 | 0.1991 |
| Mean Different-Class Distance | 0.5708 | 1.0881 |
| Overall Error Rate | 25.58% | 7.62% |

The improved model increases test accuracy by **17.96 percentage points** and reduces test loss by **64.67%**. Same-class embeddings become closer, while different-class embeddings become more separated.

## Dataset

The dataset archives are intended to be available in the [Dataset](./Dataset/) folder: `sign_mnist_train.zip` and `sign_mnist_test.zip`. The original dataset source is [Sign Language MNIST](https://github.com/Elsaraf1/sign-language).

Sign Language MNIST contains 28 × 28 grayscale images representing 24 static American Sign Language letters. J and Z are excluded because they involve motion.

| Split | Images | Pairs |
|---|---:|---:|
| Training | 21,964 | 36,720 |
| Validation | 5,491 | 9,120 |
| Test | 7,172 | 6,864 |

Pixel values are normalized by dividing by 255. The original training set is split into training (80%) and validation (20%) subsets using stratified sampling. The original test set is retained. Balanced positive and negative pairs are generated independently within each split to prevent cross-split image leakage.

- Positive pair (label 1): two images from the same class.
- Negative pair (label 0): two images from different classes.

## Model Architecture

Both models use two branches that share the same MLP weights and biases. Each branch converts an image into a 128-dimensional embedding. Euclidean distance measures the difference between the two embeddings.

| Setting | Baseline | Improved |
|---|---|---|
| Dense layers | 256 → 128 | 1024 → 256 → 256 → 128 |
| Activation | ReLU | GELU |
| Epochs | 20 | 100 |
| Batch size (pairs) | 256 | 256 |
| Optimizer | RMSprop | RMSprop |
| Learning rate | 0.001 | 0.001 |
| Dropout | 0.2 (two layers) | 0.2 (two layers) |
| Embedding dimension | 128 | 128 |
| Contrastive loss margin | 1.0 | 1.0 |
| Decision threshold | 0.5 | 0.5 |
| Random seed | 0 | 0 |
| Trainable parameters | 233,856 | 1,164,928 |

Dropout is applied after Flatten and after the first Dense layer during training only.

### Distance and Loss

The Euclidean distance is calculated as:

$$D = \lVert v_1-v_2\rVert_2$$

The implementation uses an epsilon safeguard for numerical stability. Contrastive loss is defined as:

$$L = yD^2+(1-y)\max(1-D,0)^2$$

During training, the loss guides weight and bias updates through backpropagation and RMSprop. During inference, distances below 0.5 are predicted as same-class pairs; distances greater than or equal to 0.5 are predicted as different-class pairs.

## Parameter Experiments

Fifteen single-variable experiments were conducted across six factors. Settings were selected using validation accuracy.

| Factor | Tested settings | Selected |
|---|---|---|
| Epochs | 20, 50, 100 | 100 |
| Optimizer | RMSprop, Adam, SGD, Adagrad | RMSprop |
| Learning rate | 0.0001, 0.0005, 0.001, 0.005 | 0.001 |
| First Dense layer width | 256, 512, 1024 | 1024 |
| Dense layer depth | 2, 3, 4 | 4 |
| Activation | ReLU, LeakyReLU, ELU, GELU | GELU |

The experimental baseline achieved 78.1250% validation accuracy. It is a separate training run from the final baseline reported above. The final repository includes only the two final model notebooks; individual parameter experiment notebooks are not included. The improved model combines the selected settings, so its improvement cannot be attributed to any one factor alone.

## Project Files

| File | Description |
|---|---|
| [Original_Baseline_Annotated.ipynb](./Source%20Code/Original_Baseline_Annotated.ipynb) | Baseline model, trained from scratch |
| [Improved_Model_Annotated.ipynb](./Source%20Code/Improved_Model_Annotated.ipynb) | Improved model, trained from scratch |
| `README.md` | Project overview and execution instructions |

The repository is organized as follows:

```text
SignMNIST_Final_Project/
├── README.md
├── index.html
├── Dataset/
│   ├── sign_mnist_train.zip
│   └── sign_mnist_test.zip
├── Reference Papers/
├── Presentation Slides/
├── Source Code/
│   ├── Original_Baseline_Annotated.ipynb
│   └── Improved_Model_Annotated.ipynb
└── Experimental Results/
```

The notebooks automatically create their own output folders (`Original_Baseline/` and `Improved_Model/`) and cache the dataset in `keras_data/datasets/sign-mnist/`.

## Installation

The project was developed using Python 3.10 and TensorFlow 2.15.1 on Windows. A CPU is sufficient to run the notebooks. The following commands create a compatible environment using Anaconda Prompt:

```bash
conda create -n fashion_similarity python=3.10 -y
conda activate fashion_similarity
python -m pip install tensorflow==2.15.1 "numpy<2" pandas scikit-learn matplotlib notebook ipykernel
python -m ipykernel install --user --name fashion_similarity --display-name "Python (Fashion Similarity)"
```

Optional: install `pydot` and Graphviz to export architecture diagrams. Training can proceed without these tools.

## How to Run

1. Download or clone this repository and open the `Source Code/` folder in VS Code, or launch Jupyter Notebook from that folder using `jupyter notebook`. Use that folder as the working directory for both notebooks.
2. Select the `Python (Fashion Similarity)` kernel.
3. Open `Original_Baseline_Annotated.ipynb` and run all cells in order.
4. Open `Improved_Model_Annotated.ipynb` in a fresh kernel and run all cells in order.
5. Review the printed evaluation metrics and generated output files.

Both notebooks automatically download the Sign Language MNIST CSV files if they are not already available locally, with ZIP download as a fallback. An internet connection is required for the initial download. Alternatively, use the archives in [Dataset](./Dataset/): extract `sign_mnist_train.zip` and `sign_mnist_test.zip`, then place `sign_mnist_train.csv` and `sign_mnist_test.csv` in `Source Code/keras_data/datasets/sign-mnist/` before running. Create the cache directories if needed. The notebooks do not directly read the repository-level `Dataset/` folder.

The notebooks are independent; the improved model does not require pretrained baseline weights. Pair generation can require several GB of RAM. Fixed seeds improve reproducibility, but exact results may vary with software versions and execution environments.

## Generated Outputs

Each model saves the following files in its own output directory relative to the notebook working directory. The submitted experiment results are organized in [Experimental Results](./Experimental%20Results/).

| File | Description |
|---|---|
| `learning_curve.png` | Training and validation loss |
| `distance_distribution.png` | Same-class and different-class distance distributions |
| `sign_mnist_model.h5` | Saved model |
| `sign_mnist.weights.h5` | Trained weights |
| `training_results.json` | Configuration and evaluation results |
| `base-model.png`, `siamese-model.png` | Optional architecture diagrams |

## Contributions

- Adapted the original Fashion MNIST similarity model to Sign Language MNIST.
- Implemented dataset validation, automatic download and balanced pair generation for nonconsecutive class labels.
- Conducted controlled parameter experiments and combined selected settings into an improved MLP.
- Extended evaluation with training, validation and test metrics, distance distributions and class-specific error rates.
- Added annotated notebooks and automated result export.

## Limitations

The model evaluates static image pairs, not continuous sign language or dynamic gestures. The reported results are from individual training runs, not averages across multiple random seeds. The test set was also inspected during exploratory experiments, so the final test result should not be interpreted as a completely untouched external evaluation.

## References

- [Original Fashion Similarity Model — ssabrut](https://github.com/ssabrut/fashion-similarity-model)
- [Sign Language MNIST dataset source — Elsaraf1](https://github.com/Elsaraf1/sign-language)
- [PyTorch Siamese Network Example](https://github.com/pytorch/examples/tree/main/siamese_network)
