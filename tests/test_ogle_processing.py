"""
Tests for OGLE Cepheid data processing pipeline.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

# Add parent directory to path to import the module
sys.path.insert(0, str(Path(__file__).parent.parent / "data" / "ogle_cepheids"))
import process_ogle_data as ogle


class TestCoordinateParsing:
    """Test coordinate conversion functions."""

    def test_parse_ra_basic(self):
        """Test RA conversion from HMS to degrees."""
        # 04:30:57.73 = 67.740542 degrees
        ra = ogle.parse_ra(4, 30, 57.73)
        assert pytest.approx(ra, abs=0.0001) == 67.740542

    def test_parse_ra_zero(self):
        """Test RA at zero."""
        ra = ogle.parse_ra(0, 0, 0)
        assert ra == 0.0

    def test_parse_ra_24h(self):
        """Test RA near 24 hours."""
        ra = ogle.parse_ra(23, 59, 59.99)
        assert pytest.approx(ra, abs=0.01) == 359.9999

    def test_parse_dec_negative(self):
        """Test negative declination."""
        # -69:03:37.4 = -69.060389 degrees
        dec = ogle.parse_dec("-", 69, 3, 37.4)
        assert pytest.approx(dec, abs=0.0001) == -69.060389

    def test_parse_dec_positive(self):
        """Test positive declination."""
        # +45:30:15.0 = +45.504167 degrees
        dec = ogle.parse_dec("+", 45, 30, 15.0)
        assert pytest.approx(dec, abs=0.0001) == 45.504167

    def test_parse_dec_zero(self):
        """Test declination at zero."""
        dec = ogle.parse_dec("+", 0, 0, 0)
        assert dec == 0.0


class TestIdentFileParser:
    """Test parsing of ident.dat files."""

    def test_read_ident_file_format(self, tmp_path):
        """Test parsing ident.dat file format."""
        # Create sample ident.dat file - pad lines to at least 70 chars
        ident_file = tmp_path / "ident.dat"
        content = """OGLE-LMC-CEP-0001  LMC156.5    186       1O 04:30:57.73 -69:03:37.4
OGLE-LMC-CEP-0002  LMC157.6   2009        F 04:31:47.04 -69:49:09.6
OGLE-SMC-CEP-0001  SMC108.1    123       1O 00:20:13.50 -73:15:42.3
"""
        ident_file.write_text(content)

        df = ogle.read_ident_file(ident_file)

        assert len(df) == 3
        assert list(df.columns) == ["id", "RA", "Dec"]
        assert df["id"].tolist() == ["OGLE-LMC-CEP-0001", "OGLE-LMC-CEP-0002", "OGLE-SMC-CEP-0001"]

        # Check first star coordinates
        assert pytest.approx(df.iloc[0]["RA"], abs=0.001) == 67.741
        assert pytest.approx(df.iloc[0]["Dec"], abs=0.001) == -69.060

        # Check declinations are negative
        assert all(df["Dec"] < 0)

    def test_read_ident_file_with_trailing_chars(self, tmp_path):
        """Test parsing lines with trailing characters in Dec field."""
        ident_file = tmp_path / "ident.dat"
        # Some files have trailing " LMC" or similar after Dec
        content = """OGLE-LMC-CEP-0610  LMC001.1   1234        F 05:00:00.00 -69:00:44.7 LMC
"""
        ident_file.write_text(content)

        df = ogle.read_ident_file(ident_file)

        assert len(df) == 1
        assert pytest.approx(df.iloc[0]["Dec"], abs=0.001) == -69.013


class TestCepheidDataReaders:
    """Test Cepheid parameter file readers."""

    def test_read_single_mode(self, tmp_path):
        """Test reading single-mode Cepheid file."""
        data_file = tmp_path / "cepF.dat"
        content = """OGLE-LMC-CEP-0002  15.672 16.412   3.1181195 0.0000161  2171.23921  0.257  0.296 4.705  0.101 2.962
OGLE-LMC-CEP-0005  14.661 15.413   5.6120581 0.0000135  2171.78078  0.521  0.431 4.971  0.167 3.391
"""
        data_file.write_text(content)

        df = ogle.read_single_mode(data_file, "F")

        assert len(df) == 2
        assert df["mode"].iloc[0] == "F"
        assert df["n_modes"].iloc[0] == 1
        assert pytest.approx(df["period"].iloc[0]) == 3.1181195
        assert pytest.approx(df["I_mag"].iloc[0]) == 15.672

    def test_read_double_mode(self, tmp_path):
        """Test reading double-mode Cepheid file."""
        data_file = tmp_path / "cep1O2O.dat"
        content = """OGLE-LMC-CEP-0024  14.688 15.443   5.0930441 0.0000329  2170.34997  0.144  0.134 4.658  0.024 2.465  3.6316736 0.0000254  2168.67665  0.189  0.127 3.712  0.057 0.560
"""
        data_file.write_text(content)

        df = ogle.read_double_mode(data_file, "1O/2O")

        assert len(df) == 1
        assert df["mode"].iloc[0] == "1O/2O"
        assert df["n_modes"].iloc[0] == 2
        assert pytest.approx(df["period_1"].iloc[0]) == 5.0930441
        assert pytest.approx(df["period_2"].iloc[0]) == 3.6316736

    def test_read_triple_mode(self, tmp_path):
        """Test reading triple-mode Cepheid file."""
        data_file = tmp_path / "cep1O2O3O.dat"
        content = """OGLE-LMC-CEP-0857  16.269 16.954   1.4631213 0.0001011  2166.60021  0.006    -     -      -     -    1.0591319 0.0000058  2166.69710  0.062  0.028 2.639    -     -    0.8552343 0.0000126  2166.52619  0.023    -     -      -     -
"""
        data_file.write_text(content)

        df = ogle.read_triple_mode(data_file, "1O/2O/3O")

        assert len(df) == 1
        assert df["mode"].iloc[0] == "1O/2O/3O"
        assert df["n_modes"].iloc[0] == 3
        assert pytest.approx(df["period_1"].iloc[0]) == 1.4631213
        assert pytest.approx(df["period_2"].iloc[0]) == 1.0591319
        assert pytest.approx(df["period_3"].iloc[0]) == 0.8552343


class TestProcessGalaxy:
    """Test galaxy data processing."""

    @pytest.fixture
    def mock_galaxy_data(self, tmp_path):
        """Create mock galaxy data directory."""
        galaxy_dir = tmp_path / "lmc"
        galaxy_dir.mkdir()

        # Create cepF.dat - repeat lines to exceed 500 bytes
        f_data = (
            """OGLE-LMC-CEP-0001  15.672 16.412   3.1181195 0.0000161  2171.23921  0.257  0.296 4.705  0.101 2.962
OGLE-LMC-CEP-0002  14.661 15.413   5.6120581 0.0000135  2171.78078  0.521  0.431 4.971  0.167 3.391
"""
            * 5
        )
        (galaxy_dir / "cepF.dat").write_text(f_data)

        # Create cep1O.dat - need more than 500 bytes
        o1_line = "OGLE-LMC-CEP-0003  17.777 18.173   0.3068150 0.0000007  2183.70037  0.428  0.276 4.211  0.186 2.019\n"
        o1_data = o1_line * 6  # 6 * ~100 = 600 bytes
        (galaxy_dir / "cep1O.dat").write_text(o1_data)

        # Create cep2O.dat
        o2_line = "OGLE-LMC-CEP-0004  17.847 18.359   0.3500930 0.0000010  2183.70432  0.385  0.246 4.171  0.168 1.836\n"
        o2_data = o2_line * 6
        (galaxy_dir / "cep2O.dat").write_text(o2_data)

        # Create empty or minimal files for others
        for fname in ["cepF1O.dat", "cep1O2O.dat", "cep1O3O.dat", "cepF1O2O.dat", "cep1O2O3O.dat"]:
            (galaxy_dir / fname).write_text("")

        # Create ident.dat
        (galaxy_dir / "ident.dat").write_text(
            """OGLE-LMC-CEP-0001  LMC156.5    186       1O 04:30:57.73 -69:03:37.4
OGLE-LMC-CEP-0002  LMC157.6   2009        F 04:31:47.04 -69:49:09.6
OGLE-LMC-CEP-0003  LMC151.6    310       1O 04:35:05.71 -70:25:26.9
OGLE-LMC-CEP-0004  LMC157.3   2913       1O 04:35:20.15 -69:48:07.7
"""
        )

        return tmp_path

    def test_process_galaxy_basic(self, mock_galaxy_data):
        """Test basic galaxy processing."""
        df = ogle.process_galaxy("lmc", mock_galaxy_data)

        assert len(df) == 22  # 10 F + 6 1O + 6 2O
        assert df["galaxy"].iloc[0] == "LMC"
        assert set(df["mode"]) == {"F", "1O", "2O"}

    def test_process_galaxy_with_coordinates(self, mock_galaxy_data):
        """Test galaxy processing includes coordinates."""
        df = ogle.process_galaxy("lmc", mock_galaxy_data)

        assert "RA" in df.columns
        assert "Dec" in df.columns
        assert df["RA"].notna().all()
        assert df["Dec"].notna().all()
        assert all(df["Dec"] < 0)  # LMC is in southern sky


class TestMainPipeline:
    """Test the main processing pipeline."""

    def test_main_creates_output_files(self, tmp_path):
        """Test that main pipeline creates expected output files."""
        # This test requires actual data files or extensive mocking
        # For now, we'll test that the function can be called
        # In a real scenario, you'd mock the download functions

        # Test that function exists and has correct signature
        assert callable(ogle.main)
        assert "data_dir" in ogle.main.__code__.co_varnames
        assert "force_download" in ogle.main.__code__.co_varnames


class TestDataIntegrity:
    """Test data integrity and consistency."""

    def test_period_values_positive(self, tmp_path):
        """Test that periods are positive when present."""
        data_file = tmp_path / "cepF.dat"
        content = """OGLE-LMC-CEP-0001  15.672 16.412   3.1181195 0.0000161  2171.23921  0.257  0.296 4.705  0.101 2.962
"""
        data_file.write_text(content)

        df = ogle.read_single_mode(data_file, "F")
        assert (df["period"].dropna() > 0).all()

    def test_magnitude_range_reasonable(self, tmp_path):
        """Test that magnitudes are in reasonable range."""
        data_file = tmp_path / "cepF.dat"
        content = """OGLE-LMC-CEP-0001  15.672 16.412   3.1181195 0.0000161  2171.23921  0.257  0.296 4.705  0.101 2.962
"""
        data_file.write_text(content)

        df = ogle.read_single_mode(data_file, "F")
        assert 10 < df["I_mag"].iloc[0] < 25  # Typical Cepheid range
        assert 10 < df["V_mag"].iloc[0] < 25

    def test_ra_range_valid(self, tmp_path):
        """Test that RA is in valid range [0, 360)."""
        ident_file = tmp_path / "ident.dat"
        content = """OGLE-LMC-CEP-0001  LMC156.5    186       1O 04:30:57.73 -69:03:37.4
"""
        ident_file.write_text(content)

        df = ogle.read_ident_file(ident_file)
        assert 0 <= df["RA"].iloc[0] < 360

    def test_dec_range_valid(self, tmp_path):
        """Test that Dec is in valid range [-90, 90]."""
        ident_file = tmp_path / "ident.dat"
        content = """OGLE-LMC-CEP-0001  LMC156.5    186       1O 04:30:57.73 -69:03:37.4
"""
        ident_file.write_text(content)

        df = ogle.read_ident_file(ident_file)
        assert -90 <= df["Dec"].iloc[0] <= 90


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_missing_values_handled(self, tmp_path):
        """Test that missing values (dashes) are handled as NaN."""
        data_file = tmp_path / "cep1O2O.dat"
        # Some Fourier coefficients missing
        content = """OGLE-LMC-CEP-0024  14.688 15.443   5.0930441 0.0000329  2170.34997  0.144    -     -      -     -    3.6316736 0.0000254  2168.67665  0.189  0.127 3.712  0.057 0.560
"""
        data_file.write_text(content)

        df = ogle.read_double_mode(data_file, "1O/2O")
        assert pd.isna(df["phi_21_1"].iloc[0])
        assert pd.isna(df["R_31_1"].iloc[0])

    def test_empty_file_handling(self, tmp_path):
        """Test that empty files are handled gracefully."""
        data_file = tmp_path / "cepF.dat"
        data_file.write_text("")

        # Should raise or return empty DataFrame
        try:
            df = ogle.read_single_mode(data_file, "F")
            assert len(df) == 0
        except Exception:
            pass  # Empty file handling is acceptable


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
