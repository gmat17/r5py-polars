# r5py_st: Rapid Realistic Routing with R5 in Python using Polars


**R5py_st** is a Python library based on r5py. The original package is "for rapid realistic routing on multimodal transport networks (walk, bike, public transport and car).  It provides a simple and friendly interface to R<sup>5</sup>, the Rapid Realistic Routing on Real-world and Reimagined networks, the [routing engine][r5-github] developed by Conveyal." **r5py_st** is just [**r5py**][r5py-github] library but using the [polars][polars-vignette] and [polars_st][polars_st-vignette] packages. This is an unofficial fork, not affliated with the r5py authors.

**R5py_st** offers a simple way to run R5 locally with Python on polars dataframes. It allows users to calculate travel time matrices and accessibility by different travel modes.

## Installation

**R5py_st** is available just from GitHub. To install it use ```pip install git+https://github.com/gmat17/r5py-polars```.

## Usage

Since the r5py_st doesn't really differ from the original r5py, please read its documentation! However, if you are interested in the details, the comments in the files are edited to this package.
You can find the original documentation at [r5py.readthedocs.io][rtd-link].
However, it has some differences compared to the simple r5py.
- Classes aren't dataframes anymore, use `.data` to access the result table!
- Ids keep the input type, travel_time is in Int64 with nulls.
- Uses R5 7.6.

## Acknowledgements

The r5py_st is the polars-based form of the r5py package. R5py is developed by Christoph Fink (University of Helsinki), Willem Klumpenhouwer (University of Toronto), Marus Saraiva (Instituto de Pesquisa Econômica Aplicada), Rafael Pereira (Instituto de Pesquisa Econômica Aplicada) and  Henrikki Tenkanen (Aalto University).

<!-- links used throughout the document -->
[rtd-link]: https://r5py.readthedocs.io/
[r5py-github]: https://github.com/r5py/r5py
[polars-vignette]: https://github.com/pola-rs/polars/
[polars_st-vignette]: https://github.com/oreilles/polars-st