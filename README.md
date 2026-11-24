# r5py_st: Rapid Realistic Routing with R5 in Python using Polars


**R5py_st** is a Python library based on r5py. The original package is "for rapid realistic routing on multimodal transport networks (walk, bike, public transport and car).  It provides a simple and friendly interface to R<sup>5</sup>, the Rapid Realistic Routing on Real-world and Reimagined networks, the [routing engine][r5-github] developed by Conveyal." **r5py_st** is just [**r5py**][r5py-github] library but using the [polars][polars-vignette] and [polars_st][polars_st-vignette] packages. This is an unofficial fork, not affliated with the r5py authors.

**R5py_st** offers a simple way to run R5 locally with Python on polars dataframes. It allows users to calculate travel time matrices and accessibility by different travel modes. The base version of r5_py is 1.1.7.

## Installation

**R5py_st** is available just from GitHub. To install it use ```pip install git+https://github.com/gmat17/r5py-polars```.

## Usage

Since the r5py_st doesn't really differ from the original r5py, please read its documentation! However, if you are interested in the details, the comments in the files are edited to this package.
You can find the original documentation at [r5py.readthedocs.io][rtd-link].
However, it has some differences compared to the simple r5py.
- Classes aren't dataframes anymore, use `.data` to access the result table!
- Ids keep the input type, travel_time is in Int64 with nulls.
- Uses R5 7.6.

### Example
In this example, I will show a `TravelTimeMatrix` usage example of the r5py_st package. You can access [Hungary's basemap][hun-basemap] and [BKK – Centre for Budapest Transport's GFTS][bkk-gtfs] on the linked websites.
```python
# Budapest city bounding box
to_eov = pyproj.Transformer.from_crs(4326, 23700, always_xy=True)
minx, miny = to_eov.transform(18.92, 47.35) 
maxx, maxy = to_eov.transform(19.34, 47.62)

hexagon_grid = geohexgrid_pl.make_grid_from_bounds(
    minx, miny, maxx, maxy, 250, crs=23700
)

hexagon_grid=hexagon_grid.with_columns(pl.Series(range(len(hexagon_grid))).alias('id'))
origins = hexagon_grid.with_columns(st.geom('geometry').st.centroid())
destinations = hexagon_grid.with_columns(st.geom('geometry').st.centroid())

transport_network = r5py_st.TransportNetwork(
    'hungary-260406.osm.pbf',
    [
        'budapest_gtfs.zip',
    ]
)

travel_time_matrix = r5py_st.TravelTimeMatrix(
    transport_network,
    origins=origins,
    destinations=destinations,
    transport_modes=[r5py_st.TransportMode.TRANSIT],
    departure=datetime.datetime(2026, 4, 6, 7, 0, 0),
).data
```
`travel_time_matrix` is a `polars_st.GeoDataFrame` in this case.

## Acknowledgements

The r5py_st is the polars and polars_st-based form of the r5py package. R5py is developed by Christoph Fink (University of Helsinki), Willem Klumpenhouwer (University of Toronto), Marus Saraiva (Instituto de Pesquisa Econômica Aplicada), Rafael Pereira (Instituto de Pesquisa Econômica Aplicada) and  Henrikki Tenkanen (Aalto University).

<!-- links used throughout the document -->
[rtd-link]: https://r5py.readthedocs.io/
[r5py-github]: https://github.com/r5py/r5py
[polars-vignette]: https://github.com/pola-rs/polars/
[polars_st-vignette]: https://github.com/oreilles/polars-st
[hungary-basemap]: https://download.geofabrik.de/europe/hungary/index.html
[bkk-gtfs]: https://go.bkk.hu/api/static/v1/public-gtfs/budapest_gtfs.zip