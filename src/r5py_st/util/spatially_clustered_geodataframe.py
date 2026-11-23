#!/usr/bin/env python3


"""Assign a cluster label column to a point-geometry GeoDataFrame."""

import warnings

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
            # shapely.box(
                # (data.with_columns(polars.col("geometry").st.to_srid(4326)))['geometry'].st.total_bounds()
            # )
            shapely.box(*data.select(polars_st.geom().st.to_srid(4326).st.total_bounds()).item())
        )

        # loosely based on:
        # https://github.com/geopandas/scipy2018-geospatial-data/blob/master/08-clustering.ipynb

        # coordinates = numpy.vstack(
        #     data.with_columns(polars.col('geometry').to_srid(EQUIDISTANT_CRS)['geometry'])
        #     .apply(lambda geometry: numpy.hstack(geometry.xy))
        #     .values
        # )

        epsg = EQUIDISTANT_CRS.to_epsg()
        coordinates = data.select(
            polars_st.geom().st.to_srid(epsg).st.x().alias("x"),
            polars_st.geom().st.to_srid(epsg).st.y().alias("y"),
        ).to_numpy()

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                "Could not find the number of physical cores",
                category=UserWarning,
            )
            # data["cluster"] = (
            #     sklearn.cluster.DBSCAN(
            #         eps=eps,
            #         min_samples=min_cluster_size,
            #         n_jobs=-1,
            #     )
            #     .fit(coordinates)
            #     .labels_
            # )

            labels = (
                sklearn.cluster.DBSCAN(
                    eps=eps,
                    min_samples=min_cluster_size,
                    n_jobs=-1,
                )
                .fit(coordinates)
                .labels_
            )

        data = data.with_columns(cluster=polars.Series(labels))

        return data
