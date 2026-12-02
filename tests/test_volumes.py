"""Reading volume files: what is accepted, and the clear errors for what is not."""

import re

import numpy as np
import pytest

from openmincut.volumes import CUBIC_RTOL, VolumeError, inspect_volume, read_volume

SOLID = np.zeros((3, 4, 5), dtype=bool)
SOLID[:, 1:3, 1:3] = True


def test_an_npz_must_hold_one_array(tmp_path):
    np.savez(tmp_path / "one.npz", anything=SOLID)
    assert inspect_volume(tmp_path / "one.npz").shape == SOLID.shape
    assert np.array_equal(read_volume(tmp_path / "one.npz"), SOLID)
    np.savez(tmp_path / "two.npz", solid=SOLID, labels=SOLID.astype(np.uint8))
    for read in (inspect_volume, read_volume):
        with pytest.raises(VolumeError, match=r"holds several arrays \(solid, labels\)"):
            read(tmp_path / "two.npz")


@pytest.mark.parametrize(
    "array",
    [
        np.array([[[None, 1]]], dtype=object),
        np.full((2, 2, 2), "solid"),
        np.zeros((2, 2, 2), dtype=complex),
    ],
    ids=["object", "string", "complex"],
)
def test_arrays_of_other_things_than_numbers_are_rejected(tmp_path, array):
    np.save(tmp_path / "a.npy", array, allow_pickle=True)
    np.savez(tmp_path / "a.npz", volume=array)
    for name in ("a.npy", "a.npz"):
        for read in (inspect_volume, read_volume):
            with pytest.raises(VolumeError, match="not numbers"):
                read(tmp_path / name)


def test_label_volumes_are_read_as_their_solid_and_nan_is_rejected(tmp_path):
    sitk = pytest.importorskip("SimpleITK")
    sides = SOLID.astype(np.uint8) * np.array([1, 2, 1, 2, 2], dtype=np.uint8)  # one cut: 0 / 1 / 2
    sitk.WriteImage(sitk.GetImageFromArray(sides), str(tmp_path / "sides.mhd"), True)
    np.save(tmp_path / "labels.npy", sides.astype(np.int16) * 111)  # 0, 111 and 222
    for name in ("sides.mhd", "labels.npy"):
        assert np.array_equal(read_volume(tmp_path / name), SOLID)
    np.save(tmp_path / "nan.npy", np.where(SOLID, 1.0, np.nan))
    with pytest.raises(ValueError, match="NaN"):
        read_volume(tmp_path / "nan.npy")


@pytest.fixture
def metaio(tmp_path):
    """Writes a 3 x 4 x 5 MetaIO image: metaio(name, spacing, header_edit, suffix)."""
    sitk = pytest.importorskip("SimpleITK")

    def write(name, spacing=(0.01, 0.01, 0.01), edit=None, suffix=".mhd"):
        image = sitk.GetImageFromArray(SOLID.astype(np.uint8))
        image.SetSpacing(spacing)
        path = tmp_path / f"{name}{suffix}"
        sitk.WriteImage(image, str(path))
        if edit is not None:  # the header is text, also in an .mha before its voxel data
            path.write_bytes(edit(path.read_bytes()))
        return path

    return write


def _without_spacing(data: bytes) -> bytes:
    return re.sub(rb"ElementSpacing = [^\n]*\n", b"", data)


@pytest.mark.parametrize("suffix", [".mhd", ".mha"])
def test_a_header_without_spacing_gives_no_voxel_size(metaio, suffix):
    plain = inspect_volume(metaio("plain", suffix=suffix))
    assert plain.shape == SOLID.shape and plain.voxel_size == pytest.approx(10e-6)
    assert plain.notes == ()
    path = metaio("bare", edit=_without_spacing, suffix=suffix)
    info = inspect_volume(path)
    assert info.voxel_size is None and "no ElementSpacing" in info.notes[0]  # not 1 mm
    assert inspect_volume(path, voxel_size=10e-6).notes == ()  # the user gives it: nothing to say
    assert np.array_equal(read_volume(path), SOLID)


def test_element_size_counts_as_the_spacing(metaio):
    path = metaio("sized", edit=lambda data: data.replace(b"ElementSpacing", b"ElementSize"))
    assert inspect_volume(path).voxel_size == pytest.approx(10e-6)


def test_voxels_must_be_cubic_unless_the_voxel_size_is_given(metaio):
    path = metaio("flat", spacing=(0.01, 0.01, 0.02))
    with pytest.raises(VolumeError) as error:
        inspect_volume(path)
    message = str(error.value)
    assert "voxels must be cubic" in message and "0.01 x 0.01 x 0.02 mm" in message
    assert "resample" in message.lower() and "--voxel-um" in message
    assert "readable MetaIO" not in message  # not mistaken for a damaged file
    info = inspect_volume(path, voxel_size=15e-6)
    assert info.shape == SOLID.shape and info.voxel_size is None
    assert "0.01 x 0.01 x 0.02 mm" in info.notes[0] and "15 um" in info.notes[0]


def test_cubic_means_equal_within_the_tolerance(metaio):
    almost = metaio("almost", spacing=(1.0, 1 + CUBIC_RTOL / 2, 1.0))
    assert inspect_volume(almost).voxel_size == pytest.approx(1e-3)  # the x spacing
    with pytest.raises(VolumeError, match="voxels must be cubic"):
        inspect_volume(metaio("off", spacing=(1.0, 1 + 3 * CUBIC_RTOL, 1.0)))


def test_a_given_voxel_size_that_differs_from_the_header_is_reported(metaio):
    path = metaio("ten")
    same = inspect_volume(path, voxel_size=10e-6)
    assert same.voxel_size == pytest.approx(10e-6) and same.notes == ()
    other = inspect_volume(path, voxel_size=20e-6)
    assert other.voxel_size == pytest.approx(10e-6)  # what the header says
    assert "10 um" in other.notes[0] and "20 um" in other.notes[0]
