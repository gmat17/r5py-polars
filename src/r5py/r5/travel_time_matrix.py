#!/usr/bin/env python3

"""Calculate travel times between many origins and destinations."""

import copy

# import pandas
import polars

from .base_travel_time_matrix import BaseTravelTimeMatrix
from ..util import start_jvm

import com.conveyal.r5

__all__ = ["TravelTimeMatrix"]


start_jvm()


class TravelTimeMatrix(BaseTravelTimeMatrix):
    """Compute travel times between many origins and destinations."""

    def __init__(
        self,
        transport_network,
        origins=None,
        destinations=None,
        snap_to_network=False,
        **kwargs,
    ):
        """
        Compute travel times between many origins and destinations.

        ``r5py.TravelTimeMatrix`` are child classes of ``pandas.DataFrame`` and
        support all of their methods and properties,
        see https://pandas.pydata.org/docs/

        Arguments
        ---------
        transport_network : r5py.TransportNetwork | tuple(
        pathlib.Paths | str, list(pathlib.Path | str))
            The transport network to route on. This can either be a readily
            initialised r5py.TransportNetwork or a tuple of the parameters
            passed to ``TransportNetwork.__init__()``: the path to an
            OpenStreetMap extract in PBF format, and a list of zero of more
            paths to GTFS transport schedule files.
        origins : geopandas.GeoDataFrame
            Places to find a route _from_
            Has to have a point geometry, and at least an `id` column
        destinations : geopandas.GeoDataFrame (optional)
            Places to find a route _to_
            Has to have a point geometry, and at least an `id` column
            If omitted, use same data set as for origins
        snap_to_network : bool or int, default False
            Should origin an destination points be snapped to the street network
            before routing? If `True`, the default search radius (defined in
            `com.conveyal.r5.streets.StreetLayer.LINK_RADIUS_METERS`) is used,
            if `int`, use `snap_to_network` meters as the search radius.
        **kwargs : mixed
            Any arguments than can be passed to r5py.RegionalTask:
            ``departure``, ``departure_time_window``, ``percentiles``,
            ``transport_modes``, ``access_modes``, ``egress_modes``,
            ``max_time``, ``max_time_walking``, ``max_time_cycling``,
            ``max_time_driving``, ``speed_cycling``, ``speed_walking``,
            ``max_public_transport_rides``, ``max_bicycle_traffic_stress``
        """
        super().__init__(
            transport_network,
            origins,
            destinations,
            snap_to_network,
            **kwargs,
        )
        data = self._compute()
        # FIXME(polars) [CRASH] polars DataFrames don't support `self[column] = ...` (and `self` is not a real DataFrame subclass; see base_travel_time_matrix).
        for column in data.columns:
            self
            self[column] = data[column]
        del self.transport_network

    def _compute(self):
        """
        Compute travel times from all origins to all destinations.

        Returns
        -------
        pandas.DataFrame
            A data frame containing the columns ``from_id``, ``to_id``, and
            ``travel_time``, where ``travel_time`` is the median calculated
            travel time between ``from_id`` and ``to_id`` or ``numpy.nan``
            if no connection with the given parameters was found.
            If non-default ``percentiles`` were requested: one or more columns
            ``travel_time_p{:02d}`` representing the particular percentile of
            travel time.
        """
        self._prepare_origins_destinations()
        # self.request.destinations = self.destinations
        # FIXME(polars) [CRASH] RegionalTask has no __setitem__; use `self.request.destinations = self.destinations`.
        # FIXME(polars) [CRASH] RegionalTask.destinations setter (regional_task.py ~line 272) is still pandas: `destinations.id.astype(str)`,
        # FIXME(polars) `destinations.geometry.y/.x`. Port it, e.g. `destinations['id'].cast(polars.String)` and `destinations.select(polars_st.geom().st.y()).to_series()`.
        self.request['destinations'] = self.destinations

        # od_matrix = pandas.concat(
        #     [self._travel_times_per_origin(from_id) for from_id in self.origins.id],
        #     ignore_index=True,
        # )

        od_matrix = polars.concat(
            [self._travel_times_per_origin(from_id) for from_id in self.origins['id']],
            # FIXME(polars) [CRASH] polars.concat() has no `ignore_index` argument (polars has no index). Remove it.
            ignore_index=True,
        )

        try:
            # od_matrix = od_matrix.to_crs(self._origins_crs)
            # FIXME(polars) [NOTE] polars has no `to_crs`, so this always hits AttributeError and does nothing. That's OK because the TTM has no geometry, but the try block can be removed.
            od_matrix = od_matrix.to_crs(self._origins_crs)
        except AttributeError:  # (not a GeoDataFrame)
            pass
        return od_matrix

    def _parse_results(self, from_id, results):
        """
        Parse the results of an R5 TravelTimeMatrix.

        Parse data as returned from
        `com.conveyal.r5.analyst.TravelTimeComputer.computeTravelTimes()`, cast
        data to Python types, and return as a `pandas.Dataframe`. Because of the
        way r5py and R5 interact, this parses the results of routing from one
        origin to many (all) destinations.

        Arguments
        ---------
        from_id : mixed
            The value of the ID column of the origin record to report on.
        results : `com.conveyal.r5.OneOriginResult` (Java object)

        Returns
        -------
        pandas.DataFrame
            A data frame containing the columns ``from_id``, ``to_id``, and
            ``travel_time``, where ``travel_time`` is the median calculated
            travel time between ``from_id`` and ``to_id`` or ``numpy.nan``
            if no connection with the given parameters was found.
            If non-default ``percentiles`` were requested: one or more columns
            ``travel_time_p{:02d}`` representing the particular percentile of
            travel time.
        """
        # First, create an empty DataFrame (this forces column types)
        # od_matrix = pandas.DataFrame(
        #     {
        #         "from_id": pandas.Series(dtype=str),
        #         "to_id": pandas.Series(dtype=str),
        #     }
        #     | {
        #         f"travel_time_p{percentile:d}": pandas.Series(dtype=float)
        #         for percentile in self.request.percentiles
        #     }
        # )

        od_matrix = polars.DataFrame(
            {
                "from_id": polars.Series(dtype=str),
                "to_id": polars.Series(dtype=str),
            }
            | {
                f"travel_time_p{percentile:d}": polars.Series(dtype=float)
                for percentile in self.request.percentiles
            }
        )

        # first assign columns with correct length (`to_id`),
        # only then fill `from_id` (it’s a scalar)
        # FIXME(polars) [CRASH] No column assignment in polars, and no attribute access (`.id`). Build the frame directly instead:
        # FIXME(polars)     polars.DataFrame({'from_id': [str(from_id)] * n, 'to_id': self.destinations['id'].cast(polars.String), ...})
        od_matrix["to_id"] = self.destinations.id
        # od_matrix["to_id"] = self.destinations.id
        od_matrix["from_id"] = from_id

        for p, percentile in enumerate(self.request.percentiles):
            # FIXME(polars) [CHECK] getValues()[p] is a Java int[]. Convert it explicitly (list(...) / numpy.asarray) before building a polars column.
            travel_times = results.travelTimes.getValues()[p]
            od_matrix[f"travel_time_p{percentile:d}"] = travel_times

            # R5 always routes from/to next street segment
            # (results in >0 travel time for from_id==to_id)
            # od_matrix.loc[
            #     (od_matrix.from_id == od_matrix.to_id),
            #     f"travel_time_p{percentile:d}",
            # ] = 0
            od_matrix = od_matrix.with_columns(
                polars.when(polars.col('from_id')==polars.col('to_id'))
                .then(0)
                .otherwise(polars.col(f'travel_time_p{percentile:d}'))
                .alias(f'travel_time_p{percentile:d}')
            # FIXME(polars) [LOGIC] This .filter(from_id == to_id) keeps ONLY the diagonal and throws away every other OD pair! Delete the .filter(...).
            ).filter(polars.col('from_id')==polars.col('to_id'))

        # rename percentile column if only median requested (the default)
        if self.request.percentiles == [50]:
            # FIXME(polars) [CRASH] polars rename takes a mapping directly: `.rename({'travel_time_p50': 'travel_time'})` (there is no `columns=`).
            od_matrix = od_matrix.rename(columns={"travel_time_p50": "travel_time"})

        # R5’s NULL value is MAX_INT32
        od_matrix = self._fill_nulls(od_matrix)

        # re-index (and don’t keep the old index as a new column)
        # FIXME(polars) [CRASH] polars has no index, so there is no reset_index. Delete this line.
        od_matrix = od_matrix.reset_index(drop=True)

        return od_matrix

    def _travel_times_per_origin(self, from_id):
        request = copy.copy(self.request)
        # request.origin = self.origins[self.origins.id == from_id].geometry.item()
        # request['origin'] = self.origins[self.origins['id'] == from_id].geometry.item()
        # FIXME(polars) [CRASH] polars doesn't support boolean-mask indexing `df[mask]`; use .filter(polars.col('id') == from_id).
        # FIXME(polars) [CRASH] The geometry is WKB bytes, not a shapely Point, so `.y/.x` in RegionalTask.origin fail. Convert it:
        # FIXME(polars)     self.origins.filter(...).select(polars_st.geom().st.to_shapely()).item()
        # FIXME(polars) [CRASH] `request['origin'] = ...` needs __setitem__; use `request.origin = ...`.
        request['origin'] = self.origins[self.origins['id'] == from_id]['geometry'].item()

        travel_time_computer = com.conveyal.r5.analyst.TravelTimeComputer(
            request, self.transport_network
        )
        results = travel_time_computer.computeTravelTimes()

        od_matrix = self._parse_results(from_id, results)

        return od_matrix
