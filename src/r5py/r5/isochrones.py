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
import simplification.cutil

from .base_travel_time_matrix import BaseTravelTimeMatrix
from .transport_mode import TransportMode
from .travel_time_matrix import TravelTimeMatrix
from ..util import SpatiallyClusteredGeoDataFrame

__all__ = ["Isochrones"]


EMPTY_POINT = shapely.Point()
R5_CRS = "EPSG:4326"

CONCAVE_HULL_BUFFER_SIZE = 20.0  # metres
CONCAVE_HULL_RATIO = 0.3

VERY_SMALL_BUFFER_SIZE = 0.001  # turn points into polygons


class Isochrones(BaseTravelTimeMatrix):
    """Compute polygons of equal travel time from a destination."""

    _r5py_attributes = BaseTravelTimeMatrix._r5py_attributes + [
        "_isochrones",
        "isochrones",
        "point_grid_resolution",
        "point_grid_sample_ratio",
    ]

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
        # FIXME(polars) [CRASH at import] polars.Duration only accepts time units 'ms'/'us'/'ns'; 'm' raises. Even with 'ms', the ints would mean milliseconds.
        # FIXME(polars) Use e.g. `polars.Series([datetime.timedelta(minutes=m) for m in range(0, 61, 15)])`. A mutable default arg is also risky.
        # FIXME answer: I used this polars.Series([datetime.timedelta(minutes=m) for m in range(0, 61, 15)]) but please think on better answers!
        isochrones=polars.int_range(0, 61, 15, eager=True).cast(polars.Duration("m")), # noqa: B008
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
            ).with_columns(polars.col('geometry').st.set_srid(4326))
        self.origins = origins
        self.isochrones = isochrones

        self.point_grid_resolution = point_grid_resolution
        self.point_grid_sample_ratio = max(0.01, min(1.0, point_grid_sample_ratio))

        travel_times = TravelTimeMatrix(
            transport_network,
            origins=self.origins,
            destinations=self.destinations,
            # FIXME(polars) [CRASH] Series.max() already returns a Python timedelta, which has no .item(). Use self.isochrones.max().
            # FIXME corrected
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
            for column in data.columns:
                # FIXME(polars) [CRASH] No `self[column] = ...` in polars (see the subclassing note in base_travel_time_matrix.py).
                # FIXME answer I don't understand the problem
                self[column] = data[column]
            # self.set_geometry("geometry")

        del self.transport_network

    def _compute_isochrones_from_travel_times(self, travel_times):
        # travel_times = travel_times.dropna().groupby("to_id").min().reset_index()
        # FIXME(polars) [CHECK] Original dropna() dropped nulls. If _fill_nulls is fixed to produce nulls, this must be .drop_nulls(), not .drop_nans().
        travel_times = travel_times.drop_nans().group_by('to_id').min()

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
            # FIXME(polars) [CRASH] polars has no `.empty`; use `if not reached_nodes.is_empty():`.
            if not reached_nodes.is_empty():
                # reached_nodes = SpatiallyClusteredGeoDataFrame(
                #     reached_nodes, eps=(2.0 * self.point_grid_resolution)
                # ).to_crs(self.transport_network.EQUIDISTANT_CRS)
                # FIXME(polars) [CRASH] SpatiallyClusteredGeoDataFrame (util/spatially_clustered_geodataframe.py) is still pure geopandas and returns a
                # FIXME(polars) geopandas.GeoDataFrame, so none of the polars calls below work on its result. Port that util first.
                reached_nodes = SpatiallyClusteredGeoDataFrame(
                    reached_nodes, eps = (2.0 * self.point_grid_resolution)
                # FIXME(polars) [LOGIC] Must REPROJECT (`.st.to_srid`), not relabel (`set_srid`).
                # FIXME(polars) [CRASH] EQUIDISTANT_CRS is a pyproj.CRS object; polars-st needs an int SRID: self.transport_network.EQUIDISTANT_CRS.to_epsg()
                # FIXME(polars) (this can return None for a custom CRS; check GoodEnoughEquidistantCrs).
                ).with_columns(polars.col('geometry').st.set_srid(self.transport_network.EQUIDISTANT_CRS))
                isochrone_polygons = polars.concat(
                    [
                        (
                            # reached_nodes[reached_nodes["cluster"] != -1]
                            # .dissolve(by="cluster")
                            # .concave_hull(ratio=CONCAVE_HULL_RATIO)
                            # .buffer(VERY_SMALL_BUFFER_SIZE)

                            # FIXME(polars) [LOGIC] Typo: `!= 1` should be `!= -1` (-1 = DBSCAN noise).
                            reached_nodes.filter(polars.col('cluster') != 1)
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
                            # FIXME(polars) [LOGIC] Should be `== -1`; this branch is for the unclustered noise points. Right now clustered points are buffered twice and noise is lost.
                            reached_nodes.filter(polars.col('cluster') != -1).select(
                                polars_st.geom().st.buffer(VERY_SMALL_BUFFER_SIZE)
                            )
                        ),
                    ]
                # ).union_all()
                ).select(polars_st.geom().st.union_all()).item()

                # isochrones["travel_time"].append(isochrone)
                # isochrones["geometry"].append(isochrone_polygons)
                # FIXME(polars) [CRASH] `isochrones` is a dict here, so .filter() raises AttributeError, and travel_time/geometry are never collected. Restore:
                # FIXME(polars)     isochrones['travel_time'].append(isochrone); isochrones['geometry'].append(isochrone_polygons)
                isochrones.filter(polars.col('travel_time'))

        # isochrones = geopandas.GeoDataFrame(
        #     isochrones, geometry="geometry", crs=self.transport_network.EQUIDISTANT_CRS
        # )

        # FIXME(polars) [LOGIC] Set the SRID now: .with_columns(polars_st.geom().st.set_srid(EQUIDISTANT_CRS.to_epsg())). The to_srid(R5_CRS) below needs a known source CRS.
        isochrones = polars_st.GeoDataFrame(
            isochrones, geometry_name='geometry'
        )# add crs with .with_columns() if needed

        # clip smaller isochrones by larger isochrones
        # (concave_hull’s ratio parameter depends on input shapes and does not
        # produce the same results, e.g., around bridges or at the coast line)
        # for row in range(len(isochrones) - 2, 0, -1):
        #     isochrones.loc[row, "geometry"] = shapely.intersection(
        #         isochrones.loc[row, "geometry"], isochrones.loc[row + 1, "geometry"]
        #     )

        for row in range(len(isochrones) - 2, 0, -1):
            # FIXME(polars) [CRASH] isochrones[row, 'geometry'] is WKB bytes; shapely.intersection needs shapely objects (shapely.from_wkb(...)), and
            # FIXME(polars) the result must be converted back with shapely.to_wkb. A vectorised option is polars_st.geom().st.intersection(polars_st.geom().shift(-1)).
            # FIXME(polars) [NOTE] range(..., 0, -1) never touches row 0. That's inherited from upstream r5py, but probably meant to be -1.
            isochrones[row, "geometry"] = shapely.intersection(
                isochrones[row, "geometry"], isochrones[row + 1, "geometry"]
            )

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

        isochrones = isochrones.with_columns(  
            # FIXME(polars) [LOGIC] from_shapely() drops the SRID, so .st.to_srid() has no source CRS. Add .st.set_srid(<equidistant epsg>) first.
            polars_st.from_shapely(  
                polars_st.geom()  
                .st.buffer(CONCAVE_HULL_BUFFER_SIZE)  
                .st.boundary()  
                .st.multi()                                # LineString → MultiLineString  
                .st.to_shapely()  
                .map_elements(  
                    lambda mls: shapely.MultiLineString(  
                        [  
                            simplification.cutil.simplify_coords_vwp(  
                                ls.coords, self.point_grid_resolution * 5.0  
                            )  
                            for ls in mls.geoms  
                        ]  
                    ),  
                    return_dtype=polars.Object,  
                )  
            # FIXME(polars) [CRASH] R5_CRS is the string 'EPSG:4326'. polars-st reads a string as a COLUMN NAME, so use the int 4326 (define R5_SRID = 4326).
            ).st.to_srid(R5_CRS)  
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
            destinations = destinations.with_columns(
                # FIXME(polars) [CRASH] snap_to_network expects a whole frame/series, but map_elements passes one WKB value at a time.
                # FIXME(polars) Call it once on the frame: destinations = self.transport_network.snap_to_network(destinations).
                polars.col('geometry').map_elements(self.transport_network.snap_to_network)
            )
            destinations = (  
                destinations  
                .filter(~polars_st.geom().st.is_empty())  
                .with_columns(polars_st.geom().st.normalize())  
                .unique()  
            )

            # with snapping, sometimes we end up with clumps of points
            # below, we try to form clusters, from all clusters we retain
            # one geometry, only
            # FIXME(polars) [CRASH] Same as above: SpatiallyClusteredGeoDataFrame still returns geopandas.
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

            # FIXME(polars) [LOGIC] Several issues in this concat: column name typo 'clusters' -> 'cluster'; with_columns(...) adds a bool column
            # FIXME(polars) instead of filtering (use .filter(polars.col('cluster') != -1)); the second part (rows with cluster == -1) is
            # FIXME(polars) missing; and the final .select('id', 'geometry') was dropped. set_srid(R5_CRS) also needs the int 4326.
            destinations = polars.concat(
                [
                    (
                        destinations
                        .with_columns(polars.col('clusters')!=-1)
                        .group_by('cluster')
                        .first()
                    ).with_columns(polars.col('geometry').st.set_srid(R5_CRS))
                ]
            )

            if self.point_grid_sample_ratio < 1.0:
                # FIXME(polars) [CRASH] polars uses `fraction=`, not `frac=`: destinations.sample(fraction=self.point_grid_sample_ratio).
                destinations = destinations.sample(frac=self.point_grid_sample_ratio)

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

        # FIXME(polars) [CRASH] polars.TimedeltaIndex doesn't exist. Check e.g. `isinstance(isochrones, polars.Series) and isochrones.dtype == polars.Duration`.
        if not isinstance(isochrones, polars.TimedeltaIndex):
            # isochrones = pandas.to_timedelta(isochrones, unit="minutes")
            # FIXME(polars) [CRASH] polars.duration is a lazy expression builder with different kwargs. For ints-as-minutes use:
            # FIXME(polars)     polars.Series([datetime.timedelta(minutes=int(m)) for m in isochrones])
            isochrones = polars.duration(isochrones, unit='minutes')
        try:
            # do not compute for 0 travel time
            # FIXME(polars) [CRASH] polars Series has no .drop(value). Use isochrones.filter(isochrones != datetime.timedelta(0)); the KeyError try/except is then unnecessary.
            isochrones = isochrones.drop(datetime.timedelta(0))
        except KeyError:
            pass
        self._isochrones = isochrones

    @property
    def _regular_point_grid(self):
        # FIXME(polars) [CHECK] `shapely.ops` is not imported explicitly (`import shapely` doesn't load it). Upstream worked because geopandas imported it; add `import shapely.ops`.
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
            # FIXME(polars) [CHECK] geohexgrid_pl's crs param is typed `str | None`, but a pyproj.CRS is passed. Verify that it sets the grid SRID; otherwise the to_srid below has no source CRS.
            crs=self.transport_network.EQUIDISTANT_CRS,
        )
        # grid["geometry"] = grid["geometry"].centroid
        # grid["id"] = grid.index
        # grid = grid[["id", "geometry"]].to_crs(R5_CRS)
        grid = (  
            grid  
            .with_columns(polars_st.geom().st.centroid())  
            .with_row_index("id")  
            .select("id", "geometry")  
            # FIXME(polars) [CRASH] to_srid('EPSG:4326'): the string is read as a column name. Use 4326.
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
                    # FIXME(polars) [CRASH] to_srid(<pyproj.CRS>) needs an int SRID: EQUIDISTANT_CRS.to_epsg(). Same for the R5_CRS string 2 lines down -> 4326.
                    # FIXME answer: In this way? I'm not sure with my solution
                    polars_st.geom().st.to_srid(self.transport_network.EQUIDISTANT_CRS.to_epsg())  
                    .st.buffer(speed * max(self.isochrones).total_seconds())  
                    .st.to_srid(R5_CRS.to_epsg())  
                )  
                .select(polars_st.geom().st.union_all())  
                .item()  
            )  
            
            # FIXME(polars) [CHECK] clip_geom is raw WKB bytes; wrap it so polars-st sees a geometry literal: polars.lit(clip_geom, dtype=polars.Binary).
            grid = grid.filter(polars_st.geom().st.intersects(clip_geom))

        # return grid.copy()
        return grid.clone()
