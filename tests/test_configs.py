"""Configuration files: reading and checking them; the Compton `scanner:` block."""
import logging

import pytest

from metreco.common.io.yaml_config import check_keys, load_yaml_mapping
from metreco.compton.coresi.main import KNOWN_KEYS, resolve_config
from metreco.compton.geometry import ring_cameras
from metreco.errors import ConfigError
from metreco.pet.reconstruction.config import ReconConfig
from metreco.pet.sinogram.config import SinogramConfig


def test_load_yaml_mapping_returns_the_mapping(tmp_path):
    path = tmp_path / "a.yaml"
    path.write_text("a: 1\nb: [2, 3]\n")
    assert load_yaml_mapping(path) == {"a": 1, "b": [2, 3]}


@pytest.mark.parametrize("text", ["", "- a\n- b\n", "just text", "a: [1\nb: 2\n"])
def test_load_yaml_mapping_rejects_anything_else_in_one_line(tmp_path, text):
    path = tmp_path / "a.yaml"
    path.write_text(text)
    with pytest.raises(ConfigError) as exc:
        load_yaml_mapping(path)
    assert str(path) in str(exc.value)
    assert "\n" not in str(exc.value)


def test_check_keys_names_the_unknown_keys_and_the_place():
    check_keys({"a": 1}, ["a", "b"], "conf.yaml")
    with pytest.raises(ConfigError, match=r"conf\.yaml: unknown key.*'c'"):
        check_keys({"a": 1, "c": 2}, ["a", "b"], "conf.yaml")


def test_written_extraction_template_loads(tmp_path):
    from metreco.cli import main
    from metreco.common.io.extraction_config import load_extraction_config

    path = tmp_path / "extraction.yaml"
    assert main(["extract", "--write-template", str(path)]) == 0
    assert load_extraction_config(path).outputs == ("pet", "cx")


def _config(**sections):
    """Every section of a Compton configuration, with every key the code reads."""
    config = {
        "log_dir": "logs",
        "data": {"file_name": "events.h5", "E0": 511, "n_events": 10, "max_ARM_sigma": 0,
                 "doppler_calib": "single_gauss", "n_best": 5, "n_subsample": 5,
                 "d_min": 0, "E1_max": 250, "E1_min": 0, "ring_min": 0,
                 "data_type": "HDF5"},
        "scanner": {"n_sectors": 12, "scanner_radius_mm": 110.0, "crystal_length_mm": 20.0},
        "volume": {"volume_dimensions": [20, 20, 20], "n_voxels": [5, 5, 5],
                   "volume_centre": [0, 0, 0], "mask_radius_mm": 10},
        "sensitivity": {
            "sensitivity_model": "crystal_lattice", "sub_E": 10, "sub_N": [2, 2, 2],
            "include_attenuation": 1, "chunk_size": 10, "cos_power": 1, "save_dir": ".",
            "file_name": None, "d_min": 0, "E1_max": 250, "ring_min": 0,
            "lm_max_arm_sigma": 0, "lm_min_e1_keV": 0, "doppler_calib": None,
            "selection_eff": None,
            "lattice": {"n_depth": 2, "cry_stride": 1, "angles_per_chunk": 2},
            "second_hit": {"enabled": True, "photoelectric": False,
                           "solid_angle_power": 2, "path_attenuation": False},
        },
        "lm_algo": {
            "algorithm": "osem", "first_iter": 0, "last_iter": 1, "save_every": 1,
            "OSEM_n_subsets": 1, "OSEM_subset_schedule": None, "batch_size": 10, "gamma": 1.0,
            "proj_impl": "matmul", "cone_thickness": "arm",
            "forward_model": {"cos_power": 0, "rho_power": 2, "first_hit_attenuation": True},
            "model": None, "use_attenuation": True, "n_sigma": 2, "width_factor": 1,
            "maximum_cone_thickness": 0.5, "voxel_integration": False, "arm_sigma_scale": 1.0,
            "energy_kernel": "beta", "fixed_arm_sigma_deg": 0, "use_sensitivity": 0,
            "sensitivity_file": "s.h5", "save_dir": "recons", "save_file": None,
            "tv": False, "alpha_tv": 0.0, "n_tv_iter": 1, "penalty": None, "beta": 0,
            "penalty_gamma": 2, "penalty_epsilon": 0, "penalty_relax": 0,
            "penalty_precond": True,
            "background": {"enabled": False, "mode": "fraction", "fraction": 0.05,
                           "warmup_iters": 1, "S0": None, "shape": "const",
                           "gamma_scale": 1, "max_ratio": 2},
        },
        "resolutions": {"sigma_E_keV": 10, "sigma_DOI_mm": 1, "sigma_planar_mm": 0.462,
                        "doppler_C_LSO": 0.02294},
    }
    config.update(sections)
    return config


def test_scanner_block_becomes_the_cameras(tmp_path):
    config = resolve_config(_config(), tmp_path / "config.yaml")
    assert config["cameras"] == ring_cameras()
    assert "scanner" not in config


def test_empty_scanner_block_gives_the_default_ring(tmp_path):
    config = resolve_config(_config(scanner=None), tmp_path / "config.yaml")
    assert config["cameras"] == ring_cameras()


def test_scanner_and_cameras_together_are_refused(tmp_path):
    with pytest.raises(ConfigError, match="scanner.*cameras"):
        resolve_config(_config(cameras=ring_cameras()), tmp_path / "config.yaml")


def test_neither_scanner_nor_cameras_is_refused(tmp_path):
    config = _config()
    del config["scanner"]
    with pytest.raises(ConfigError, match="scanner"):
        resolve_config(config, tmp_path / "config.yaml")


def test_complete_configurations_do_not_warn(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="CORESI"):
        resolve_config(_config(), tmp_path / "config.yaml")
        handwritten = _config(cameras=ring_cameras())
        del handwritten["scanner"]
        handwritten["cameras"]["common_attributes"]["n_submodules_per_side"] = 2
        resolve_config(handwritten, tmp_path / "config.yaml")
    assert not caplog.records


def test_unknown_compton_key_warns_and_runs(tmp_path, caplog):
    config = _config()
    config["lm_algo"]["n_iteratons"] = 20
    with caplog.at_level(logging.WARNING, logger="CORESI"):
        resolved = resolve_config(config, tmp_path / "config.yaml")
    assert "lm_algo.n_iteratons" in caplog.text
    assert resolved["lm_algo"]["n_iteratons"] == 20


@pytest.mark.parametrize("path", [
    "volumes", "data.dmin", "volume.voxels", "sensitivity.sub_e",
    "sensitivity.lattice.depth", "sensitivity.second_hit.power", "lm_algo.forward_model.cos",
    "lm_algo.background.frac", "resolutions.sigma_E",
    "cameras.n_camera", "cameras.common_attributes.pitch", "cameras.position_11.centre",
])
def test_unknown_keys_are_named_in_every_section(path, tmp_path, caplog):
    config = _config(cameras=ring_cameras())
    del config["scanner"]
    *sections, key = path.split(".")
    node = config
    for section in sections:
        node = node[section]
    node[key] = 1
    with caplog.at_level(logging.WARNING, logger="CORESI"):
        resolve_config(config, tmp_path / "config.yaml")
    assert f"'{path}'" in caplog.text
    assert len(caplog.records) == 1


def test_doppler_calib_under_lm_algo_is_a_known_key(tmp_path, caplog):
    config = _config()
    config["lm_algo"]["doppler_calib"] = "some_fit.npz"
    with caplog.at_level(logging.WARNING, logger="CORESI"):
        resolve_config(config, tmp_path / "config.yaml")
    assert not caplog.records


def test_refused_keys_are_not_reported_as_ignored(tmp_path, caplog):
    # sieve_sigma_mm is refused by the reconstruction, E1_min already here
    config = _config()
    config["lm_algo"]["sieve_sigma_mm"] = 1
    with caplog.at_level(logging.WARNING, logger="CORESI"):
        resolve_config(config, tmp_path / "config.yaml")
    config = _config()  # resolve_config changed the first one
    config["sensitivity"]["E1_min"] = 1
    with caplog.at_level(logging.WARNING, logger="CORESI"):
        with pytest.raises(ConfigError, match="lm_min_e1_keV"):
            resolve_config(config, tmp_path / "config.yaml")
    assert not caplog.records


def test_unknown_scanner_key_is_refused_with_the_valid_ones(tmp_path):
    with pytest.raises(ConfigError, match="scanner_radius.*scanner_radius_mm"):
        resolve_config(_config(scanner={"scanner_radius": 120}), tmp_path / "config.yaml")


@pytest.mark.parametrize("scanner", [
    False, 0, "ring", [],
    {"scanner_radius_mm": "110"}, {"scanner_radius_mm": None}, {"scanner_radius_mm": float("inf")},
    {"scanner_radius_mm": float("nan")}, {"crystal_length_mm": "20"}, {"crystal_length_mm": None},
    {"crystal_length_mm": True}, {"n_sectors": True}, {"n_sectors": None}, {"n_sectors": "12"},
])
def test_invalid_scanner_values_are_refused(scanner, tmp_path):
    with pytest.raises(ConfigError, match="scanner"):
        resolve_config(_config(scanner=scanner), tmp_path / "config.yaml")


def test_known_keys_table_covers_the_sections():
    assert {"", "data", "scanner", "cameras", "cameras.common_attributes",
            "cameras.position_N", "volume", "sensitivity", "sensitivity.lattice",
            "sensitivity.second_hit", "lm_algo", "lm_algo.forward_model",
            "lm_algo.background", "resolutions"} == set(KNOWN_KEYS)


def _pet_yaml(tmp_path, text):
    path = tmp_path / "pet.yaml"
    path.write_text(text)
    return path


def test_unknown_key_is_refused_with_the_valid_ones(tmp_path):
    path = _pet_yaml(tmp_path, "n_subset: 4\n")
    with pytest.raises(ConfigError, match=r"pet\.yaml: unknown key.*'n_subset'.*'n_subsets'"):
        ReconConfig.from_yaml(path)


def test_source_keys_and_variants_of_a_pet_config_are_accepted(tmp_path):
    path = _pet_yaml(tmp_path, "source_type: point\nsource_kwargs: {position_mm: [0, 0, 0]}\n"
                               "variants:\n  short: {n_iterations: 1}\n  bad: {n_iter: 1}\n")
    assert ReconConfig.from_yaml(path).n_iterations == 3
    assert ReconConfig.from_yaml(path, variant="short").n_iterations == 1
    with pytest.raises(ConfigError, match=r"variant bad.*'n_iter'"):
        ReconConfig.from_yaml(path, variant="bad")
    with pytest.raises(ConfigError, match="no variant 'other'.*bad, short"):
        ReconConfig.from_yaml(path, variant="other")


def test_pet_numbers_written_as_text_are_converted(tmp_path):
    path = _pet_yaml(tmp_path, "prior_delta: 1e-3\nchunk_size: 1e6\nrandoms_path:\n"
                               "fov_mm: [20, '2e1', 20]\n")
    config = ReconConfig.from_yaml(path)
    assert config.prior_delta == 0.001
    assert config.chunk_size == 1_000_000 and isinstance(config.chunk_size, int)
    assert config.randoms_path == ""
    assert config.fov_mm == [20, 20.0, 20]


@pytest.mark.parametrize("line", [
    "n_subsets: many", "n_subsets: 2.5", "n_subsets: 0", "psf_sigma_mm: [1]", "use_doi: 'yes'",
    "sensitivity_path: 3", "output_dir: 3", "image_shape: 40", "image_shape: [40, 40]",
    "fov_mm: [a, 1, 1]", "algorithm: mlem", "sens_doi_blur_policy: truncate",
    # ranges
    "n_iterations: 0", "n_subsets: -1", "chunk_size: 0", "image_shape: [10, 0, 10]",
    "fov_mm: [20, -20, 20]", "n_doi_bins: 0", "save_every: 0", "psf_sigma_mm: -1",
    "interaction_depth_mm: -1", "n_files: -1", "prior: rdp", "prior: huber",
])
def test_pet_value_of_the_wrong_type_names_file_and_key(line, tmp_path):
    path = _pet_yaml(tmp_path, line + "\n")
    with pytest.raises(ConfigError, match=rf"pet\.yaml: .*{line.split(':')[0]}"):
        ReconConfig.from_yaml(path)


@pytest.mark.parametrize("text", ["", "- a\n"])
def test_pet_config_that_is_not_a_mapping_is_refused(text, tmp_path):
    for cls in (ReconConfig, SinogramConfig):
        with pytest.raises(ConfigError, match=r"pet\.yaml"):
            cls.from_yaml(_pet_yaml(tmp_path, text))


@pytest.mark.parametrize("line", [
    "n_r: many", "n_phi: 2.5", "n_z: 0", "n_dz: -4", "use_doi: 'no'", "r_min_mm: [1]",
    "r_min_mm: 50", "z_max_mm: -20", "interaction_depth_mm: -1", "listmode_path: 3",
])
def test_sinogram_value_of_the_wrong_type_or_range_names_file_and_key(line, tmp_path):
    path = _pet_yaml(tmp_path, line + "\n")
    with pytest.raises(ConfigError, match=rf"pet\.yaml: .*{line.split(':')[0]}"):
        SinogramConfig.from_yaml(path)


def test_unknown_sinogram_key_is_refused(tmp_path):
    with pytest.raises(ConfigError, match="'n_rr'"):
        SinogramConfig.from_yaml(_pet_yaml(tmp_path, "n_rr: 4\n"))
