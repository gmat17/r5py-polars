#!/usr/bin/env python3

"""Calculate travel times between many origins and destinations."""

import copy

import polars
import polars_st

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

        ``r5py_st.TravelTimeMatrix`` result is available as `.data`, a `polars_st.GeoDataFrame object`.
        All functions from `polars` and `polars_st` are working.
        See https://docs.pola.rs/api/python/stable/reference/index.html and https://oreilles.github.io/polars-st/

        Arguments
        ---------
        transport_network : r5py_st.TransportNetwork | tuple(
        pathlib.Paths | str, list(pathlib.Path | str))
            The transport network to route on. This can either be a readily
            initialised r5py_st.TransportNetwork or a tuple of the parameters
            passed to ``TransportNetwork.__init__()``: the path to an
            OpenStreetMap extract in PBF format, and a list of zero of more
            paths to GTFS transport schedule files.
        origins : polars_st.GeoDataFrame
            Places to find a route _from_
            Has to have a point geometry, and at least an `id` column
        destinations : polars_st.GeoDataFrame (optional)
            Places to find a route _to_
            Has to have a point geometry, and at least an `id` column
            If omitted, use same data set as for origins
        snap_to_network : bool or int, default False
            Should origin an destination points be snapped to the street network
            before routing? If `True`, the default search radius (defined in
            `com.conveyal.r5.streets.StreetLayer.LINK_RADIUS_METERS`) is used,
            if `int`, use `snap_to_network` meters as the search radius.
        **kwargs : mixed
            Any arguments than can be passed to r5py_st.RegionalTask:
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
        self.data = self._compute()
        del self.transport_network

    def _compute(self):
        """
        Compute travel times from all origins to all destinations.

        Returns
        -------
        polars.DataFrame
            A data frame containing the columns ``from_id``, ``to_id``, and
            ``travel_time``. ``from_id`` and ``to_id`` keep the datatype of the 
            ``id`` column. ``travel_time`` is the median calculated
            travel time between ``from_id`` and ``to_id`` or ``null``
            if no connection with the given parameters was found.
            If non-default ``percentiles`` were requested, there is one column
            ``travel_time_p{percentile}`` per percentile instead (for example
            ``travel_time_p25``)
        """
        self._prepare_origins_destinations()
        # self.request.destinations = self.destinations
        self._prepare_origins_destinations()
        self.request.destinations = self.destinations
        

        od_matrix = polars.concat(
            [self._travel_times_per_origin(from_id) for from_id in self.origins['id']],
        )

        try:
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
        way r5py_st and R5 interact, this parses the results of routing from one
        origin to many (all) destinations.

        Arguments
        ---------
        from_id : mixed
            The value of the ID column of the origin record to report on.
        results : `com.conveyal.r5.OneOriginResult` (Java object)

        Returns
        -------
        polars.DataFrame
            A data frame containing the columns ``from_id``, ``to_id``, and
            ``travel_time``. ``from_id`` and ``to_id`` keep the datatype of the 
            ``id`` column. ``travel_time`` is the median calculated
            travel time between ``from_id`` and ``to_id`` or ``null``
            if no connection with the given parameters was found.
            If non-default ``percentiles`` were requested, there is one column
            ``travel_time_p{percentile}`` per percentile instead (for example
            ``travel_time_p25``)
        """

        n = self.destinations.height
        from_dtype = self.origins.schema["id"]
        to_dtype = self.destinations.schema["id"]

        if from_dtype == to_dtype:
            od_matrix = polars.DataFrame({
                "from_id": polars.repeat(from_id, n, dtype=from_dtype, eager=True),
                "to_id": self.destinations["id"],
            })
        else:
            od_matrix = polars.DataFrame({
                "from_id": polars.repeat(str(from_id), n, dtype=polars.String, eager=True),
                "to_id": self.destinations["id"].cast(polars.String),
            })

        for p, percentile in enumerate(self.request.percentiles):
            column = f"travel_time_p{percentile:d}"
            travel_times = results.travelTimes.getValues()[p]
            od_matrix = od_matrix.with_columns(polars.Series(column, travel_times))

            od_matrix = od_matrix.with_columns(
                polars.when(polars.col("from_id") == polars.col("to_id"))
                .then(0)
                .otherwise(polars.col(column))
                .alias(column)
            )

        # rename percentile column if only median requested (the default)
        if self.request.percentiles == [50]:
            od_matrix = od_matrix.rename({"travel_time_p50": "travel_time"})

        # R5’s NULL value is MAX_INT32
        od_matrix = self._fill_nulls(od_matrix)

        return od_matrix

    def _travel_times_per_origin(self, from_id):
        request = copy.copy(self.request)

        request.origin = (
            self.origins.filter(polars.col('id')==from_id)
            .select(polars_st.geom().st.to_shapely())
            .item()
        )

        travel_time_computer = com.conveyal.r5.analyst.TravelTimeComputer(
            request, self.transport_network
        )
        results = travel_time_computer.computeTravelTimes()

        od_matrix = self._parse_results(from_id, results)

        return od_matrix
