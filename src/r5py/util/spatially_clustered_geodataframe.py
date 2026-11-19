#!/usr/bin/env python3


"""Assign a cluster label column to a point-geometry GeoDataFrame."""

import warnings
# FIXME(polars) [TODO] This util is still geopandas-only but is called from isochrones.py on polars frames. Port it:
# FIXME(polars) take coordinates via df.select(polars_st.geom().st.to_srid(epsg).st.x(), ...st.y()).to_numpy(),
# FIXME(polars) then df.with_columns(cluster=polars.Series(labels)).

# import geopandas
import polars_st
import polars
import numpy
import shapely
import sklearn.cluster

from .good_enough_equidistant_crs import GoodEnoughEquidistantCrs

__all__ = ["SpatiallyClusteredGeoDataFrame"]


class SpatiallyClusteredGeoDataFrame:
    """Assign a cluster label column to a point-geometry GeoDataFrame."""

    def __new__(cls, data, eps=200.0, min_cluster_size=3):
        """
        Assign a cluster label column to a point-geometry GeoDataFrame.

        Arguments:
        ----------
        data : geopandas.GeoDataFrame
            input data set
        eps : int | float
            EPS parameter to a DBSCAN cluster algorithm, the maximum
            intra-cluster distance between two points
        min_cluster_size : int
            Do not form clusters with less members
        """
        # data = geopandas.GeoDataFrame(data)
        data = polars_st.GeoDataFrame(data)

        EQUIDISTANT_CRS = GoodEnoughEquidistantCrs(
            # shapely.box(*data.with_columns(pl.col("geometry").st.to_srid(4326))).geometry.total_bounds)
            shapely.box(
                (data.with_columns(polars.col("geometry").st.to_srid(4326)))['geometry'].st.total_bounds()
            )
        )

        # loosely based on:
        # https://github.com/geopandas/scipy2018-geospatial-data/blob/master/08-clustering.ipynb

        coordinates = numpy.vstack(
            # data.to_crs(EQUIDISTANT_CRS)["geometry"]
            data.with_columns(polars.col('geometry').to_srid(EQUIDISTANT_CRS)['geometry'])
            .apply(lambda geometry: numpy.hstack(geometry.xy))
            .values
        )

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                "Could not find the number of physical cores",
                category=UserWarning,
            )
            data["cluster"] = (
                sklearn.cluster.DBSCAN(
                    eps=eps,
                    min_samples=min_cluster_size,
                    n_jobs=-1,
                )
                .fit(coordinates)
                .labels_
            )

        return data
