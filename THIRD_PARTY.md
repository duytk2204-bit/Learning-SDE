# Licensing and attribution

## Project materials

Trần Khánh Duy and Đoàn Phú Quý license their original software under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for credits and [CITATION.cff](CITATION.cff) for the software citation.

The authors license their own experimental results in the JSON files under `data/seminar/`, `data/table2_T1/` and `data/pen/` under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit the authors, link to [Learning-SDE](https://github.com/duytk2204-bit/Learning-SDE) and the license, and indicate changes. This grant excludes third-party material embedded in those files.

The authors retain copyright in the [seminar report](23110078_23110112_BaoCaoSeminar.pdf) and its original text and illustrations. The software license does not cover the PDF or report excerpts. Published comparison values in Tables 3.8, 4.1 and 4.4 come from Tables 2, 6 and 5 of [Liao, Lyons, Yang and Ni](https://arxiv.org/abs/1908.08286), respectively.

## Pen-Digit software

The [upstream Pen-Digit directory](https://github.com/logsigRNN/learn_sde/tree/b21d28f5cfbaf9b045bad1607784d3f12b8ec330/Pen-digit_learning) provides three files under the [upstream Apache License 2.0](legacy/LICENSE).

- `legacy/FeatureSetCalculation_Lib.py`
- `legacy/GetSeqMnistData.py`
- `legacy/LSTM_Learning_Lib.py`

Git normalizes line endings. The project also reused the raw sequence preparation block from the upstream Pen-digit_example notebook in `legacy/pen_tho.py` and added the evaluation and logging wrapper.

## Pen-Digit data

E. Alpaydin and F. Alimoglu (1996). [Pen-Based Recognition of Handwritten Digits](https://doi.org/10.24432/C5MG6K). UCI Machine Learning Repository. The [dataset page](https://archive.ics.uci.edu/dataset/81/pen+based+recognition+of+handwritten+digits) lists the original trajectory files and the [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/).

The package includes the decompressed training and test files `data/pen/pendigits-orig.tra` and `data/pen/pendigits-orig.tes`, plus `pendigits-orig.names`. The experiments preprocess trajectories at runtime. Keep the dataset attribution and license link and identify changes when redistributing the data.

## External dependencies

The main environment uses [NumPy](https://numpy.org/doc/stable/license.html), [SciPy](https://github.com/scipy/scipy/blob/main/LICENSE.txt), [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE), [PyYAML](https://github.com/yaml/pyyaml/blob/main/LICENSE) and [tqdm](https://github.com/tqdm/tqdm/blob/master/LICENCE). See [requirements.txt](requirements.txt) for versions. [Colab CLI](https://github.com/googlecolab/google-colab-cli) handles remote execution. [legacy/setup.sh](legacy/setup.sh) installs the separate TensorFlow and Keras environment. These packages are obtained separately and retain their own licenses.
