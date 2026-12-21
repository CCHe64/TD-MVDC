# TD-MVDC

**Tracking Differentiator-based Multiview Dilated Characteristics** for univariate time series classification.

Changchun He and Xin Huo. *2024 IEEE 22nd International Conference on Industrial Informatics (INDIN)*, pp. 1–6. [Paper](https://doi.org/10.1109/INDIN58382.2024.10774314)

## Method

1. A tracking differentiator creates first- and second-order differential views of the input series.
2. Dilation mapping reorders the original and differential views at several rates. TSFresh extracts statistical features from each reordered series.
3. ANOVA F scores rank the extracted features. Ridge classifiers fit on different fractions of the ranked features and combine their predictions by hard voting.

## Repository files

| File | Purpose |
| --- | --- |
| [Tracking Differentiator-based Multiview Dilated Characteristics.ipynb](Tracking%20Differentiator-based%20Multiview%20Dilated%20Characteristics.ipynb) | Reference implementation of `TDMVDCClassifier` and an ArrowHead classification example. |

## Quick start

Clone the repository and install the dependencies in the Python 3.10 environment used by Jupyter.

~~~bash
git clone https://github.com/CCHe64/TD-MVDC.git
cd TD-MVDC
python -m pip install notebook "numpy==1.24.4" "scipy==1.9.1" "scikit-learn==1.0.2" "numba==0.58.1" "aeon==0.8.1" "pandas==1.5.3" "tsfresh==0.20.2" "stumpy==1.12.0" "statsmodels==0.14.4" "matplotlib==3.8.4" "setuptools==80.9.0"
jupyter notebook "Tracking Differentiator-based Multiview Dilated Characteristics.ipynb"
~~~

For this environment, remove the unused `from sktime.utils.data_io import load_from_tsfile_to_dataframe` line in the first code cell. The example loads data through aeon. The pinned scikit-learn version supports the notebook's ridge normalization setting.

Run the notebook in order. The example trains on the predefined ArrowHead training split and prints test accuracy. The defaults use the TSFresh `efficient` feature set, two tracking-differentiator filter factors of `2`, and feature retention ratios from `0.1` to `0.5`. For another dataset, pass equal-length univariate series of shape `(n_cases, 1, n_timepoints)` and integer training labels to `fit`.

### Use with aeon

aeon 1.7.0 provides `aeon.classification.feature_based.TDMVDCClassifier`. Use a separate environment for that implementation and follow its dependency and parameter documentation. [aeon API](https://www.aeon-toolkit.org/en/v1.7.0/api_reference/auto_generated/aeon.classification.feature_based.TDMVDCClassifier.html)

## Benchmark results

The figure compares TD-MVDC with feature-based classifiers and 1NN-DTW on 85 UCR datasets.

![Critical difference diagram for TD-MVDC and five comparison methods](https://github.com/user-attachments/assets/088203f8-529f-4376-91c5-a32212a9c9a5)

## Citation

~~~bibtex
@inproceedings{he2024tdmvdc,
  author    = {He, Changchun and Huo, Xin},
  title     = {Tracking Differentiator-based Multiview Dilated Characteristics for Time Series Classification},
  booktitle = {2024 IEEE 22nd International Conference on Industrial Informatics (INDIN)},
  year      = {2024},
  pages     = {1--6},
  publisher = {IEEE},
  doi       = {10.1109/INDIN58382.2024.10774314}
}
~~~
