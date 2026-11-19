#!/usr/bin/env python3

"""Utility functions for validating input data."""

from .exceptions import NoIDColumnError, NonUniqueIDError, NoCrsError
import polars_st

__all__ = ["check_od_data_set"]


def check_od_data_set(od_data_set):
    """Check whether an origin/destination data set fulfils certain minimum criteria.

    Checks whether `od_data_set` has an `id` column with unique values, and a coordinate
    reference system defined. Raises a `r5py.util.exceptions.NoIDColumnError`, a
    `r5py.util.exceptions.NonUniqueIDError`, or a `r5py.util.exceptions.NoCrsError`
    otherwise.

    Arguments
    ---------
        od_data_set : polars_st.GeoDataFrame
            The origin/destination data set to check.
    """
    if "id" not in od_data_set.columns:
        raise NoIDColumnError("Data set must contain an 'id' column.")
    if not od_data_set["id"].n_unique() == od_data_set.height:
        raise NonUniqueIDError("Id values must be unique.")
    # if od_data_set.crs is False:
    # FIXME(polars) [LOGIC] Condition is inverted: it raises when every row HAS an SRID. A missing CRS is SRID 0, so use
    # FIXME(polars)     `if (od_data_set.select(polars_st.srid()) == 0).to_series().any():`
    if (od_data_set.select(polars_st.srid()) != 0).to_series().all():
        raise NoCrsError("Data set has to have a coordinate reference system defined.")
