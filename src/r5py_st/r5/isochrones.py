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
# R5_CRS = "EPSG:4326"
R5_CRS = 4326

CONCAVE_HULL_BUFFER_SIZE = 20.0  # metres
CONCAVE_HULL_RATIO = 0.3

VERY_SMALL_BUFFER_SIZE = 0.001  # turn points into polygons


class Isochrones(BaseTravelTimeMatrix):
    """Compute polygons of equal travel time from a destination."""

    # _r5py_attributes = BaseTravelTimeMatrix._r5py_attributes + [
    #     "_isochrones",
    #     "isochrones",
    #     "point_grid_resolution",
    #     "point_grid_sample_ratio",
    # ]

    # def __init__(
    #     self,
    #     transport_network,
    #     origins,
    #     isochrones=pandas.timedelta_range(  # noqa: B008
    #         start=datetime.timedelta(minutes=0),  # noqa: B008
    #         end=datetime.timedelta(hours=1),  # noqa: B008
    #         freq=datetime.timedelta(minutes=15),  # noqa: B008
    #     ),
    #     point_grid_resolution=100,
    #     point_grid_sample_ratio=1.0,
    #     **kwargs,
    # ):
    def __init__(  
        self,  
        transport_network,  
        origins,  
        #isochrones=polars.int_range(0, 61, 15, eager=True).cast(polars.Duration("m")), # noqa: B008
        isochrones=(15, 30, 45, 60),
        point_grid_resolution=100,  
        point_grid_sample_ratio=1.0,  
        **kwargs,  
    ):
        """
        Compute polygons of equal travel time from one or more destinations.

        ``r5py.Isochrones`` are child classes of ``geopandas.GeoDataFrame`` and
        support all of their methods and properties, see
        https://geopandas.org/en/stable/docs.html

        Arguments
        ---------
        transport_network : r5py.TransportNetwork | tuple(str, list(str), dict)
            The transport network to route on. This can either be a readily
            initialised r5py.TransportNetwork or a tuple of the parameters
            passed to ``TransportNetwork.__init__()``: the path to an OpenStreetMap
            extract in PBF format, a list of zero of more paths to GTFS transport
            schedule files, and a dict with ``build_config`` options.
        origins : geopandas.GeoDataFrame | shapely.Point
            Place(s) to find a route _from_
            Must be/have a point geometry. If multiple origin points are passed,
            isochrones will be computed as minimum travel time from any of them.
        isochrones : pandas.TimedeltaIndex | collections.abc.Iterable[int]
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
            Any arguments than can be passed to r5py.RegionalTask:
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
            # origins = geopandas.GeoDataFrame(
            #     {
            #         "id": [
            #             "origin",
            #         ],
            #         "geometry": [
            #             origins,
            #         ],
            #     },
            #     crs=R5_CRS,
            # )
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

            # for column in data.columns:
                # self[column] = data[column]
            # self.set_geometry("geometry")

        del self.transport_network

    def _compute_isochrones_from_travel_times(self, travel_times):
        # travel_times = travel_times.dropna().groupby("to_id").min().reset_index()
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
            # reached_nodes = (
            #     self.destinations.set_index("id")
            #     .join(
            #         travel_times[
            #             travel_times[travel_time_column]
            #             <= (isochrone.total_seconds() / 60)
            #         ].set_index("to_id"),
            #         how="inner",
            #     )
            #     .reset_index()
            # )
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

            # isochrone polygons might be disjoint (e.g., around metro stops)
            if not reached_nodes.is_empty():
                # reached_nodes = SpatiallyClusteredGeoDataFrame(
                #     reached_nodes, eps=(2.0 * self.point_grid_resolution)
                # ).to_crs(self.transport_network.EQUIDISTANT_CRS)
                reached_nodes = SpatiallyClusteredGeoDataFrame(
                    reached_nodes, eps = (2.0 * self.point_grid_resolution)
                ).with_columns(polars_st.geom().st.to_srid(self.transport_network.EQUIDISTANT_CRS.to_epsg()))
                isochrone_polygons = polars.concat(
                    [
                        (
                            # reached_nodes[reached_nodes["cluster"] != -1]
                            # .dissolve(by="cluster")
                            # .concave_hull(ratio=CONCAVE_HULL_RATIO)
                            # .buffer(VERY_SMALL_BUFFER_SIZE)

                            reached_nodes.filter(polars.col('cluster') != -1)
                            .group_by('cluster')
                            .agg(polars_st.geom().st.union_all())
                            .select(
                                polars_st.geom().st.concave_hull(ratio=CONCAVE_HULL_RATIO).st.buffer(VERY_SMALL_BUFFER_SIZE)
                            )
                        ),
                        (
                            # reached_nodes[reached_nodes["cluster"] == -1].buffer(
                            #     VERY_SMALL_BUFFER_SIZE
                            # )
                            reached_nodes.filter(polars.col('cluster') == -1).select(
                                polars_st.geom().st.buffer(VERY_SMALL_BUFFER_SIZE)
                            )
                        ),
                    ]
                # ).union_all()
                ).select(polars_st.geom().st.union_all()).item()

                isochrones["travel_time"].append(isochrone)
                isochrones["geometry"].append(isochrone_polygons)

        # isochrones = geopandas.GeoDataFrame(
        #     isochrones, geometry="geometry", crs=self.transport_network.EQUIDISTANT_CRS
        # )

        equidistant_srid = self.transport_network.EQUIDISTANT_CRS.to_epsg()
        
        isochrones = polars_st.GeoDataFrame(isochrones).with_columns(
            polars_st.geom().st.set_srid(equidistant_srid)
        )
        # add crs with .with_columns() if needed

        # clip smaller isochrones by larger isochrones
        # (concave_hull’s ratio parameter depends on input shapes and does not
        # produce the same results, e.g., around bridges or at the coast line)
        # for row in range(len(isochrones) - 2, 0, -1):
        #     isochrones.loc[row, "geometry"] = shapely.intersection(
        #         isochrones.loc[row, "geometry"], isochrones.loc[row + 1, "geometry"]
        #     )

        # for row in range(len(isochrones) - 2, 0, -1):
        #     isochrones[row, "geometry"] = shapely.intersection(
        #         isochrones[row, "geometry"], isochrones[row + 1, "geometry"]
        #     )

        geoms = shapely.from_wkb(isochrones["geometry"].to_list())
        for row in range(len(geoms) - 2, 0, -1):
            geoms[row] = shapely.intersection(geoms[row], geoms[row + 1])
        isochrones = isochrones.with_columns(
            geometry=polars.Series(shapely.to_wkb(geoms), dtype=polars.Binary)
        ).with_columns(polars_st.geom().st.set_srid(equidistant_srid))

        # isochrones["geometry"] = (
        #     isochrones["geometry"]
        #     .buffer(CONCAVE_HULL_BUFFER_SIZE)
        #     .boundary.apply(
        #         lambda geometry: (
        #             geometry
        #             if isinstance(geometry, shapely.MultiLineString)
        #             else shapely.MultiLineString([geometry])
        #         )
        #     )
        #     .apply(
        #         lambda multilinestring: (
        #             shapely.MultiLineString(
        #                 [
        #                     simplification.cutil.simplify_coords_vwp(
        #                         linestring.coords,
        #                         self.point_grid_resolution * 5.0,
        #                     )
        #                     for linestring in multilinestring.geoms
        #                 ]
        #             )
        #         )
        #     )
        #     .to_crs(R5_CRS)
        # )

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
            # destinations["geometry"] = self.transport_network.snap_to_network(
            #     destinations["geometry"]
            # )
            # destinations = destinations.with_columns(
            #     polars.col('geometry').map_elements(self.transport_network.snap_to_network)
            # )

            destinations = self.transport_network.snap_to_network(destinations)
            
            destinations = (  
                destinations  
                .filter(~polars_st.geom().st.is_empty())  
                .with_columns(polars_st.geom().st.normalize())  
                .unique()  
            )

            # with snapping, sometimes we end up with clumps of points
            # below, we try to form clusters, from all clusters we retain
            # one geometry, only
            destinations = SpatiallyClusteredGeoDataFrame(
                destinations, eps=(0.5 * self.point_grid_resolution)
            )

            # destinations = pandas.concat(
            #     [
            #         (
            #             destinations[destinations["cluster"] != -1]
            #             .groupby("cluster")
            #             .first()
            #             .set_crs(R5_CRS)
            #         ),
            #         destinations[destinations["cluster"] == -1],
            #     ]
            # )[["id", "geometry"]].copy()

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
        # if not isinstance(isochrones, pandas.TimedeltaIndex):
        #     isochrones = pandas.to_timedelta(isochrones, unit="minutes")
        # try:
        #     # do not compute for 0 travel time
        #     isochrones = isochrones.drop(datetime.timedelta(0))
        # except KeyError:
        #     pass
        # self._isochrones = isochrones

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
        # grid["geometry"] = grid["geometry"].centroid
        # grid["id"] = grid.index
        # grid = grid[["id", "geometry"]].to_crs(R5_CRS)
        grid = (  
            grid  
            .with_columns(polars_st.geom().st.centroid())  
            .with_row_index("id")
            .with_columns(polars.col("id").cast(polars.String))
            .select("id", "geometry")  
            .with_columns(polars_st.geom().st.to_srid(R5_CRS))   # int SRID, see note  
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

            # grid = grid.clip(
            #     (
            #         pandas.concat([self.origins] * 2)  # workaround until
            #         # https://github.com/pyproj4/pyproj/issues/1309 is fixed
            #         .to_crs(self.transport_network.EQUIDISTANT_CRS)
            #         .buffer(speed * max(self.isochrones).total_seconds())
            #         .to_crs(R5_CRS)
            #     )
            # )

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

        # return grid.copy()
        return grid.clone()
