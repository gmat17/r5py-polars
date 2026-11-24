#!/usr/bin/env python3


"""Compute polygons of equal travel time from a destination."""

import datetime
import warnings

# import geohexgrid
import geohexgrid_pl
# import geopandas
# import pandas
import polars_st
import polars
import pyproj
import shapely
import shapely.ops
import simplification.cutil

from .base_travel_time_matrix import BaseTravelTimeMatrix
from .transport_mode import TransportMode
from .travel_time_matrix import TravelTimeMatrix
from ..util import SpatiallyClusteredGeoDataFrame

__all__ = ["Isochrones"]


EMPTY_POINT = shapely.Point()
R5_CRS = 4326

CONCAVE_HULL_BUFFER_SIZE = 20.0  # metres
CONCAVE_HULL_RATIO = 0.3

VERY_SMALL_BUFFER_SIZE = 0.001  # turn points into polygons


class Isochrones(BaseTravelTimeMatrix):
    def __init__(  
        self,  
        transport_network,  
        origins,  
        isochrones=(15, 30, 45, 60),
        point_grid_resolution=100,  
        point_grid_sample_ratio=1.0,  
        **kwargs,  
    ):
        """
        Compute polygons of equal travel time from one or more destinations.

        ``r5py_st.Isochrones`` are child classes of ``geopandas.GeoDataFrame`` and
        support all of their methods and properties, see
        https://geopandas.org/en/stable/docs.html

        Arguments
        ---------
        transport_network : r5py_st.TransportNetwork | tuple(str, list(str), dict)
            The transport network to route on. This can either be a readily
            initialised r5py_st.TransportNetwork or a tuple of the parameters
            passed to ``TransportNetwork.__init__()``: the path to an OpenStreetMap
            extract in PBF format, a list of zero of more paths to GTFS transport
            schedule files, and a dict with ``build_config`` options.
        origins : polars_st.GeoDataFrame | shapely.Point
            Place(s) to find a route _from_
            A ``polars_st.GeoDataFrame`` must have a valid ``id`` column with a 
            point geometries in the ``geometry`` column and a SRID set on the 
            geometries. A ``shapely.Point`` must be/have a point geometry. 
            If multiple origin points are passed, isochrones will be computed as 
            minimum travel time from any of them.
        isochrones : collections.abc.Iterable[int]
            For which interval to compute isochrone polygons. An iterable of
            integers is interpreted as minutes.
        point_grid_resolution : int
            Distance in meters between points in the regular grid of points laid
            over the transport network’s extent that is used to compute
            isochrones.  Increase this value for performance, decrease it for
            precision.
        point_grid_sample_ratio : float
            Share of points of the point grid that are used in computation,
            ranging from 0.01 to 1.0.
            Increase this value for performance, decrease it for precision.
        **kwargs : mixed
            Any arguments than can be passed to r5py_st.RegionalTask:
            ``departure``, ``departure_time_window``, ``percentiles``,
            ``transport_modes``, ``access_modes``, ``egress_modes``,
            ``max_time``, ``max_time_walking``, ``max_time_cycling``,
            ``max_time_driving``, ``speed_cycling``, ``speed_walking``,
            ``max_public_transport_rides``, ``max_bicycle_traffic_stress`` Note
            that not all arguments might make sense in this context, and the
            underlying R5 engine might ignore some of them.  If percentiles are
            specified, the lowest one will be used for isochrone computation.
        """
        super().__init__(transport_network, **kwargs)

        if isinstance(origins, shapely.Geometry):
            origins = polars_st.GeoDataFrame(
                {
                    "id": [
                        "origin",
                    ],
                    "geometry": [
                        origins,
                    ],
                }
            ).with_columns(polars.col('geometry').st.set_srid(R5_CRS))
        self.origins = origins
        self.isochrones = isochrones

        self.point_grid_resolution = point_grid_resolution
        self.point_grid_sample_ratio = max(0.01, min(1.0, point_grid_sample_ratio))

        travel_times = TravelTimeMatrix(
            transport_network,
            origins=self.origins,
            destinations=self.destinations,
            max_time=self.isochrones.max(),
            **kwargs,
        )

        data = self._compute_isochrones_from_travel_times(travel_times)

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=(
                    "You are adding a column named 'geometry' to a GeoDataFrame "
                    "constructed without an active geometry column"
                ),
                category=FutureWarning,
            )
            
            self.data = self._compute_isochrones_from_travel_times(travel_times)

        del self.transport_network

    def _compute_isochrones_from_travel_times(self, travel_times):
        travel_times = travel_times.data.drop_nulls().group_by('to_id').min()

        if self.request.percentiles == [50]:
            travel_time_column = "travel_time"
        else:
            travel_time_column = f"travel_time_p{self.request.percentiles[0]:d}"

        isochrones = {
            "travel_time": [],
            "geometry": [],
        }

        for isochrone in self.isochrones:
            reached_nodes = (  
                self.destinations.join(  
                    travel_times.filter(  
                        polars.col(travel_time_column) <= (isochrone.total_seconds() / 60)  
                    ),  
                    left_on="id",  
                    right_on="to_id",  
                    how="inner",  
                )  
            )

            if not reached_nodes.is_empty():
                reached_nodes = SpatiallyClusteredGeoDataFrame(
                    reached_nodes, eps = (2.0 * self.point_grid_resolution)
                ).with_columns(polars_st.geom().st.to_srid(self.transport_network.EQUIDISTANT_CRS.to_epsg()))
                isochrone_polygons = polars.concat(
                    [
                        (
                            reached_nodes.filter(polars.col('cluster') != -1)
                            .group_by('cluster')
                            .agg(polars_st.geom().st.union_all())
                            .select(
                                polars_st.geom().st.concave_hull(ratio=CONCAVE_HULL_RATIO).st.buffer(VERY_SMALL_BUFFER_SIZE)
                            )
                        ),
                        (
                            reached_nodes.filter(polars.col('cluster') == -1).select(
                                polars_st.geom().st.buffer(VERY_SMALL_BUFFER_SIZE)
                            )
                        ),
                    ]
                ).select(polars_st.geom().st.union_all()).item()

                isochrones["travel_time"].append(isochrone)
                isochrones["geometry"].append(isochrone_polygons)

        equidistant_srid = self.transport_network.EQUIDISTANT_CRS.to_epsg()
        
        isochrones = polars_st.GeoDataFrame(isochrones).with_columns(
            polars_st.geom().st.set_srid(equidistant_srid)
        )

        geoms = shapely.from_wkb(isochrones["geometry"].to_list())
        for row in range(len(geoms) - 2, 0, -1):
            geoms[row] = shapely.intersection(geoms[row], geoms[row + 1])
        isochrones = isochrones.with_columns(
            geometry=polars.Series(shapely.to_wkb(geoms), dtype=polars.Binary)
        ).with_columns(polars_st.geom().st.set_srid(equidistant_srid))

        boundaries = (
            isochrones.select(
                polars_st.geom()
                .st.buffer(CONCAVE_HULL_BUFFER_SIZE)
                .st.boundary()
                .st.multi()  # LineString → MultiLineString
                .st.to_shapely()
            )
            .to_series()
            .to_list()
        )
        simplified = [
            shapely.MultiLineString(
                [
                    simplification.cutil.simplify_coords_vwp(
                        linestring.coords, self.point_grid_resolution * 5.0
                    )
                    for linestring in multilinestring.geoms
                ]
            )
            for multilinestring in boundaries
        ]
        isochrones = isochrones.with_columns(
            geometry=polars.Series(shapely.to_wkb(simplified), dtype=polars.Binary)
        ).with_columns(
            polars_st.geom().st.set_srid(equidistant_srid).st.to_srid(R5_CRS)
        )

        return isochrones

    @property
    def destinations(self):
        """A regular grid of points covering the range of the chosen transport mode."""
        try:
            return self._destinations
        except AttributeError:
            destinations = self._regular_point_grid
            destinations = self.transport_network.snap_to_network(destinations)       
            destinations = (  
                destinations  
                .filter(~polars_st.geom().st.is_empty())  
                .with_columns(polars_st.geom().st.normalize())  
                .unique()  
            )

            destinations = SpatiallyClusteredGeoDataFrame(
                destinations, eps=(0.5 * self.point_grid_resolution)
            )

            destinations = polars.concat(
                [
                    destinations.filter(polars.col("cluster") != -1).group_by("cluster").first(),
                    destinations.filter(polars.col("cluster") == -1),
                ],
                how="diagonal",
            ).select("id", "geometry")


            if self.point_grid_sample_ratio < 1.0:
                destinations = destinations.sample(fraction=self.point_grid_sample_ratio)

            self._destinations = destinations

            return destinations

    @destinations.setter
    def destinations(self, destinations):
        # https://bugs.python.org/issue14965
        super(self.__class__, self.__class__).destinations.__set__(self, destinations)

    @property
    def isochrones(self):
        """
        Compute isochrones for these travel times.

        pandas.TimedeltaIndex | collections.abc.Iterable[int]
        An iterable of integers is interpreted as minutes.
        """
        try:
            return self._isochrones
        except AttributeError:
            raise

    @isochrones.setter
    def isochrones(self, isochrones):
        if not (isinstance(isochrones, polars.Series) and isochrones.dtype == polars.Duration):
            isochrones = polars.Series([datetime.timedelta(minutes=int(m)) for m in isochrones])
            
        self._isochrones = isochrones.filter(isochrones != datetime.timedelta(0))

    @property
    def _regular_point_grid(self):
        extent = shapely.ops.transform(
            pyproj.Transformer.from_crs(
                R5_CRS,
                self.transport_network.EQUIDISTANT_CRS,
                always_xy=True,
            ).transform,
            self.transport_network.extent,
        )

        grid = geohexgrid_pl.make_grid_from_bounds( # previously called geohexgrid not geohexgrid_pl
            *extent.bounds,
            self.point_grid_resolution,
            crs=self.transport_network.EQUIDISTANT_CRS.to_epsg(),
        )
        grid = (  
            grid  
            .with_columns(polars_st.geom().st.centroid())  
            .with_row_index("id")
            .with_columns(polars.col("id").cast(polars.String))
            .select("id", "geometry")  
            .with_columns(polars_st.geom().st.to_srid(R5_CRS))
        )
        # for walking and cycling, we can clip the extent to an area reachable
        # by the (well-defined) travel speeds:
        if set(self.request.transport_modes) <= set(
            (TransportMode.WALK, TransportMode.BICYCLE)
        ):
            if TransportMode.WALK in self.request.transport_modes:
                speed = self.request.speed_walking
            if TransportMode.BICYCLE in self.request.transport_modes:
                speed = self.request.speed_cycling

            speed = speed * (1000.0 / 3600.0) * 1.1  # km/h -> m/s, plus a bit of buffer
            clip_geom = (  
                polars.concat([self.origins] * 2)  
                .select(  
                    polars_st.geom().st.to_srid(self.transport_network.EQUIDISTANT_CRS.to_epsg())  
                    .st.buffer(speed * max(self.isochrones).total_seconds())  
                    .st.to_srid(R5_CRS)  
                )  
                .select(polars_st.geom().st.union_all())  
                .item()  
            )  
            
            grid = grid.filter(polars_st.geom().st.intersects(clip_geom))

        return grid.clone()
