# -*- coding: utf-8 -*-
"""
Created on Wed Mar 29 14:30:08 2023

@author: jpeacock
"""

import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

# =============================================================================
# Imports
# =============================================================================
from mt_metadata.common.mttime import MTime

from mt_timeseries.ts_helpers import (
    _count_decimal_sig_figs,
    get_decimation_sample_rates,
    make_dt_coordinates,
)

# =============================================================================


class TestGetDecimationSampleRates(unittest.TestCase):
    def test_4096_to_1(self):
        self.assertListEqual([512, 64, 8, 1], get_decimation_sample_rates(4096, 1, 8))

    def test_1000_to_1(self):
        self.assertListEqual([125, 16, 2, 1], get_decimation_sample_rates(1000, 1, 8))

    def test_1000_to_1000(self):
        self.assertListEqual([1000], get_decimation_sample_rates(1000, 1000, 8))


class TestMakeDtCoordinates(unittest.TestCase):
    def test_input_none(self):
        dt = make_dt_coordinates(None, None, 16)

        with self.subTest("start"):
            self.assertEqual(
                MTime(time_stamp=dt[0]), MTime(time_stamp="1980-01-01T00:00:00")
            )
        with self.subTest("end"):
            self.assertEqual(
                MTime(time_stamp=dt[-1]), MTime(time_stamp="1980-01-01T00:00:15")
            )
        with self.subTest("length"):
            self.assertEqual(16, len(dt))

    def test_sig_figs_ms(self):
        dt = make_dt_coordinates("1980-01-01T00:00:00.0010", 1, 16)

        with self.subTest("start"):
            self.assertEqual(
                MTime(time_stamp=dt[0]), MTime(time_stamp="1980-01-01T00:00:00.001")
            )
        with self.subTest("end"):
            self.assertEqual(
                MTime(time_stamp=dt[-1]), MTime(time_stamp="1980-01-01T00:00:15.001")
            )
        with self.subTest("length"):
            self.assertEqual(16, len(dt))

    def test_sig_figs_us(self):
        dt = make_dt_coordinates("1980-01-01T00:00:00.0000010", 1, 16)

        with self.subTest("start"):
            self.assertEqual(
                MTime(time_stamp=dt[0]), MTime(time_stamp="1980-01-01T00:00:00.000001")
            )
        with self.subTest("end"):
            self.assertEqual(
                MTime(time_stamp=dt[-1]), MTime(time_stamp="1980-01-01T00:00:15.000001")
            )
        with self.subTest("length"):
            self.assertEqual(16, len(dt))

    def test_sig_figs_ns(self):
        dt = make_dt_coordinates("1980-01-01T00:00:00.0000000010", 1, 16)

        with self.subTest("start"):
            self.assertEqual(
                MTime(time_stamp=dt[0]),
                MTime(time_stamp="1980-01-01T00:00:00.000000001"),
            )
        with self.subTest("end"):
            self.assertEqual(
                MTime(time_stamp=dt[-1]),
                MTime(time_stamp="1980-01-01T00:00:15.000000001"),
            )
        with self.subTest("length"):
            self.assertEqual(16, len(dt))

    def test_sr_sig_figs_ms(self):
        dt = make_dt_coordinates("1980-01-01T00:00:00.000", 16, 16)

        with self.subTest("start"):
            self.assertEqual(
                MTime(time_stamp=dt[0]), MTime(time_stamp="1980-01-01T00:00:00.00")
            )
        with self.subTest("end"):
            self.assertEqual(
                MTime(time_stamp=dt[-1]), MTime(time_stamp="1980-01-01T00:00:00.9375")
            )
        with self.subTest("length"):
            self.assertEqual(16, len(dt))

    def test_sr_sig_figs_us(self):
        dt = make_dt_coordinates("1980-01-01T00:00:00.00000", 256, 16)

        with self.subTest("start"):
            self.assertEqual(
                MTime(time_stamp=dt[0]), MTime(time_stamp="1980-01-01T00:00:00.0000")
            )
        with self.subTest("end"):
            self.assertEqual(
                MTime(time_stamp=dt[-1]), MTime(time_stamp="1980-01-01T00:00:00.058594")
            )
        with self.subTest("length"):
            self.assertEqual(16, len(dt))

    def test_sr_sig_figs_ns(self):
        dt = make_dt_coordinates("1980-01-01T00:00:00.00000", 4096, 16)

        with self.subTest("start"):
            self.assertEqual(
                MTime(time_stamp=dt[0]), MTime(time_stamp="1980-01-01T00:00:00.0000")
            )
        with self.subTest("end"):
            self.assertAlmostEqual(
                MTime(time_stamp=dt[-1]).epoch_seconds,
                MTime(time_stamp="1980-01-01T00:00:00.003662109").epoch_seconds,
                6,
            )
        with self.subTest("length"):
            self.assertEqual(16, len(dt))

    def test_fix_issue_263(self):
        """
            Note that passing endtime explicitly vs not can causing different values in time coordinates.


        Returns
        -------

        """
        end_str = "2023-10-14T19:47:31.176479359+00:00"
        start_str = "2023-10-14T19:47:23.978079359+00:00"

        dt = 0.13088
        sr = 1 / dt
        n_samples = 56

        tmp1 = make_dt_coordinates(
            start_str, sample_rate=sr, n_samples=n_samples, end_time=end_str
        )
        tmp2 = make_dt_coordinates(
            start_str, sample_rate=sr, n_samples=n_samples, end_time=None
        )

        if sys.version_info >= (3, 9):
            delta_t1 = tmp1.diff()[1:]  # fails in python 3.8
            delta_t2 = tmp2.diff()[1:]  # fails in python 3.8

            # This assertion indicates that delta_t1 is uniform, whereas delta_t2 is not.
            assert len(delta_t1.unique()) == 1
            assert len(delta_t2.unique()) == 2

            # This assertion indicates that the difference is in the first delta.
            assert delta_t1[0] != delta_t2[0]
            assert (delta_t1[1:] == delta_t2[1:]).all()


class TestMakeDtCoordinatesWholeSteps(unittest.TestCase):
    """Whole steps are built in int64: the same index as date_range gives"""

    @staticmethod
    def date_range_index(start, sample_rate, n_samples):
        start = MTime(time_stamp=start)
        end = start + (n_samples - 1) / sample_rate
        dt = pd.date_range(start=start.iso_no_tz, end=end.iso_no_tz, periods=n_samples)
        test_sf = max(
            _count_decimal_sig_figs(str(start)),
            _count_decimal_sig_figs(1 / sample_rate),
        )
        for freq, limit in [("ms", 3), ("us", 6), ("ns", 9)]:
            if test_sf < limit:
                return dt.round(freq=freq)
        return dt

    @staticmethod
    def linspace_sizes(*args, **kwargs):
        """Sizes of the np.linspace calls behind make_dt_coordinates"""
        with mock.patch.object(np, "linspace", wraps=np.linspace) as linspace:
            dt = make_dt_coordinates(*args, **kwargs)
        return dt, [call.args[2] for call in linspace.call_args_list]

    def test_same_as_date_range(self):
        for sample_rate in [1, 8, 10, 100, 128, 256, 1000, 1024, 4000, 4096, 24000]:
            for n_samples in [2, 3, 101, 36001]:
                for start in [
                    "2020-01-01T00:00:00",
                    "2023-09-22T13:51:26.001",
                    "2020-01-01T00:00:00.123456",
                ]:
                    with self.subTest(f"{sample_rate} Hz {n_samples} {start}"):
                        pd.testing.assert_index_equal(
                            make_dt_coordinates(start, sample_rate, n_samples),
                            self.date_range_index(start, sample_rate, n_samples),
                            exact=True,
                        )

    def test_end_time_off_the_grid(self):
        start, end = "2020-01-01T00:00:00", "2020-01-01T00:00:00.200400"
        dt, sizes = self.linspace_sizes(start, 10, 3, end_time=end)
        with self.subTest("whole step"):
            self.assertNotIn(3, sizes)
        with self.subTest("rounded"):
            pd.testing.assert_index_equal(
                dt,
                pd.date_range(start=start, end=end, periods=3).round(freq="ms"),
                exact=True,
            )

    def test_whole_step_path(self):
        """date_range builds the index only when the step is not whole"""
        for sample_rate, whole in [(1000, True), (1024, False)]:
            _, sizes = self.linspace_sizes("2023-09-22T13:51:26.001", sample_rate, 1001)
            with self.subTest(f"{sample_rate} Hz"):
                self.assertEqual(1001 not in sizes, whole)


class TestDecimalSigFigs(unittest.TestCase):
    def test_sig_figs(self):
        for ii in range(1, 12, 1):
            value = f".{ii:0{ii}}1"
            sig_figs = _count_decimal_sig_figs(value)
            with self.subTest(value):
                self.assertEqual(sig_figs, ii + 1)


# =============================================================================
# Run
# =============================================================================
if __name__ == "__main__":
    unittest.main()
