# CNV-Classifier

CNV-Classifier is a command-line program that performs cancer classification on gene CNV profiles of the
following format: 2507 1 Mb bins.

It can classify the following 9 types/groups of cancer:

* Bladder Urothelial Carcinoma
* Breast invasive carcinoma
* Cervical squamous cell carcinoma and endocervical adenocarcinoma
* Colon Rectum adenocarcinoma
* Liver hepatocellular carcinoma
* Lung adenocarcinoma
* Pancreatic adenocarcinoma
* Prostate adenocarcinoma
* Stomach adenocarcinoma and Esophageal carcinoma

The top 3 predictions are produced for each sample.

## Installation

Currently CNV-Classifier can only be run with a local Python environment. This may be your OS's Python install,
or a virtual environment creating using venv, Conda, etc.

### Dependencies

`python` (3.12+). Other versions may not work correctly.

* `numpy`
* `tqdm`
* `scikit-learn`
* `imbalanced-learn`

### Model

As the model is too large to be stored on Git, it is hosted on HuggingFace. Download the `.pkl` file representing the model
[here](https://huggingface.co/Zeepheru/cnv-heir-classifier/blob/main/heir_clf.pkl), and place it in the `./src/models`
directory.

## Usage

Clone this repository into an empty directory.

Then from the root projecct directory, run `python -m classifier`, along with the inputs and options specified below.

```plaintext
python -m classifier [input-paths] [output-options] [options]
```

### Input Paths

CNV-Classifer accepts `.csv` and `.npy` files as inputs.

* `.csv`: Each sample is a row with 2507 columns. Missing values will be filled with `0.0`.
* `.npy`: File should have a single 2d array with 2507 columns.

Inputs can be entered as files (e.g. `./in/input1.npy`) or as directories (e.g. `./in/`). If a directory is specified,
only valid files within the directory's **top level** will be read.

A mix of different inputs can be specified simultaneously in the input paths field. Samples will be concatenated in
the order they are specified.

### Output Options

CNV-Classifier produces the **top 3** type predictions for each sample.

By default, CNV-Classifier will only print the first 5 samples.

It can also output to a file. To do this, use the `-o, --output` option and supply a file name.

CNV-Classifier currently only supports `.csv` outputs.

### Options

* `-v, --verbose`: Enable verbose statements.
* `-h, --help`: Show list of options.

---

![demo](docs/demo.gif)
